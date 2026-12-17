"""
行业邻接矩阵构建器。

设计要点(每一条都对应一个会让实验悄悄失效的坑):
  1. 时点正确  —— 用"计入日期"判断某股票在某天属于哪个行业,不能拿今天的分类回溯 2008 年
  2. 按日对齐  —— CSI300 每天的成分股都在变,邻接矩阵必须按当天的股票列表现场构建
  3. mask 过滤 —— drop_extreme 砍掉 5% 样本后 N 变 N',矩阵必须同步砍,漏了不报错只变差
  4. 代码归一  —— Qlib 是 'SH600000',申万是 '600000',不统一就全变孤立点
  5. 缺失容忍  —— 退市/查不到的股票 = 孤立点(整行 0),不能崩

用法:
    from industry_graph import IndustryGraph
    ig = IndustryGraph("industry_raw.csv", level=1)

    # 训练循环里
    adj = ig.adj_for(instruments, date)        # [N, N] torch tensor
    adj = ig.apply_mask(adj, mask)             # drop_extreme 之后
"""
import re
import zlib
import numpy as np
import pandas as pd

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


# ---------------------------------------------------------------- 代码归一化
def normalize_code(x) -> str:
    """
    把各种写法统一成 6 位数字字符串。
        'SH600000' -> '600000'
        '600000.SH' -> '600000'
        'sz000001' -> '000001'
        600000     -> '600000'
    """
    s = str(x).strip().upper()
    m = re.search(r"(\d{6})", s)
    return m.group(1) if m else s


# ---------------------------------------------------------------- 主类
class IndustryGraph:

    def __init__(self, csv_path, level=1, symbol_col=None,
                 industry_col=None, date_col=None, verbose=True,
                 shuffle_seed=None, shuffle_mode='daily'):
        """
        level: 1=申万一级(31个,推荐) 2=二级 3=三级
               一级下 CSI300 每只股票平均约 10 个同行,矩阵密度约 3%,信号够
               二级平均只剩 2 个同行,太稀疏,λ 基本学不到东西
        其余参数留空则自动猜列名;猜错了就手动指定。
        """
        self.level = level
        self.verbose = verbose
        # 随机图对照(消融 A)。非 None 时,每天在【当天这批股票内部】置换行业标签。
        # 置换保持标签多重集不变 -> 密度与度分布与真图完全相同,只打乱"谁和谁同行"。
        self.shuffle_seed = shuffle_seed
        # 'daily'：每天重新置换（原随机图对照）；'fixed'：每只股票一个固定随机键，按键排序后依次领取
        # 当天真实标签的多重集 —— 当天的行业个数与各行业股票数与真图完全相同，而成员在成分股不变
        # 的时段内固定不变（2026-09-24，审稿意见：区分「行业内容」与「分组稳定性」）。
        assert shuffle_mode in ('daily', 'fixed'), shuffle_mode
        self.shuffle_mode = shuffle_mode

        df = None
        for enc in ("utf-8-sig", "gbk", "utf-8"):
            try:
                df = pd.read_csv(csv_path, dtype=str, encoding=enc)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        if df is None:
            raise ValueError(f"{csv_path} 编码识别失败,试过 utf-8-sig / gbk / utf-8")
        df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
        self.symbol_col = symbol_col or self._guess(
            df, ["symbol", "股票代码", "证券代码"])
        self.date_col = date_col or self._guess(
            df, ["start_date", "计入日期", "起始日期"])
        self.industry_col = industry_col or self._guess_industry(df, level)

        if self.symbol_col is None or self.industry_col is None:
            raise ValueError(
                f"列名没猜出来。实际列名是: {list(df.columns)}\n"
                f"请手动传 symbol_col= 和 industry_col="
            )

        df = df[[c for c in [self.symbol_col, self.industry_col, self.date_col]
                 if c is not None]].copy()
        df.columns = (["symbol", "industry"] +
                      (["start_date"] if self.date_col else []))
        df["symbol"] = df["symbol"].map(normalize_code)
        df = df.dropna(subset=["symbol", "industry"])

        # 申万数字代码是嵌套的: 480301 -> 一级 48 / 二级 4803 / 三级 480301
        # 如果这一列是 6 位纯数字,按 level 截断;是中文行业名就原样保留
        vals = df["industry"].astype(str).str.strip()
        if vals.str.fullmatch(r"\d{6}").mean() > 0.8:
            keep = {1: 2, 2: 4, 3: 6}[level]
            df["industry"] = vals.str[:keep]
            self.code_truncated = keep
            if verbose:
                print(f"  检测到 6 位申万数字代码,按 level={level} "
                      f"截取前 {keep} 位作为行业标签")
        else:
            self.code_truncated = None

        if "start_date" in df.columns:
            df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")
            df = df.sort_values(["symbol", "start_date"])
            self.point_in_time = df["start_date"].notna().any()
        else:
            self.point_in_time = False

        self.table = df.reset_index(drop=True)

        # 不做时点对齐时的快速查表
        self._latest = (self.table.groupby("symbol")["industry"]
                        .last().to_dict())

        self._cache = {}     # {(date, instruments_key): np.ndarray}
        self.miss_log = {}   # 记录查不到行业的股票,最后统一报告
        # 行业指示分支用的固定词表（按标签排序），查不到的股票用下标 n_industries
        self.vocab = {lab: i for i, lab in enumerate(sorted(self.table["industry"].unique()))}
        self.n_industries = len(self.vocab)
        self._index_cache = {}

        if verbose:
            n_ind = self.table["industry"].nunique()
            print(f"[IndustryGraph] 载入 {len(self._latest)} 只股票, "
                  f"{n_ind} 个行业(level={level}), "
                  f"时点对齐={'开' if self.point_in_time else '关'}")
            # 合理性检查:申万一级约 31 个,二级约 130,三级约 350
            expect = {1: (25, 60), 2: (90, 200), 3: (250, 500)}[level]
            if not expect[0] <= n_ind <= expect[1]:
                print(f"  [!] level={level} 预期约 {expect[0]}-{expect[1]} "
                      f"个行业,实际 {n_ind} 个。层级可能取错了。")
            if not self.point_in_time:
                print("  [!] 没有计入日期列,只能用最新分类。"
                      "论文里要写明这是一个已知的轻微前视。")

    # ------------------------------------------------------------ 查行业
    def industry_of(self, instruments, date=None):
        """返回长度 N 的行业标签数组,查不到的记为 None。"""
        codes = [normalize_code(i) for i in instruments]

        if self.point_in_time and date is not None:
            ts = pd.Timestamp(date)
            sub = self.table[self.table["start_date"] <= ts]
            mapping = sub.groupby("symbol")["industry"].last().to_dict()
        else:
            mapping = self._latest

        out, missing = [], []
        for c in codes:
            v = mapping.get(c)
            out.append(v)
            if v is None:
                missing.append(c)

        if missing:
            self.miss_log[str(date)] = missing
        return out

    # ------------------------------------------------------------ 建矩阵
    def build_adj(self, labels, self_loop=False, row_normalize=False, date=None, codes=None):
        """
        labels: 长度 N 的行业标签(None = 孤立点)
        返回 [N, N] float32,adj[i,j]=1 表示 i,j 同行业
        """
        if self.shuffle_seed is not None:
            labels = self._shuffle_labels(labels, date, codes)

        n = len(labels)
        adj = np.zeros((n, n), dtype=np.float32)

        # 按行业分组,组内两两置 1(比双重循环快得多)
        groups = {}
        for i, lab in enumerate(labels):
            if lab is not None:
                groups.setdefault(lab, []).append(i)
        for idx in groups.values():
            if len(idx) > 1:
                idx = np.array(idx)
                adj[np.ix_(idx, idx)] = 1.0

        if not self_loop:
            np.fill_diagonal(adj, 0.0)

        if row_normalize:
            s = adj.sum(axis=1, keepdims=True)
            adj = np.divide(adj, s, out=np.zeros_like(adj), where=s > 0)

        return adj

    def _shuffle_labels(self, labels, date, codes=None):
        """
        随机图对照:在当天这批股票内部置换行业标签。

        必须在【当天这批】里置换,不能在全库置换 —— 全库置换会把 CSI300 的股票
        映射到行业分布不同的股票上,密度就不再相同,对照也就不成立了。

        随机源用 crc32 而不是 hash():Python 3 对字符串的 hash 每个进程都不同,
        用它会让同一次实验两次运行结果不一致。

        shuffle_mode='fixed'（固定随机分组）:不按日期抽,而是给每只股票一个由 (shuffle_seed, 代码) 决定的
        固定随机键;当天有行业标签的股票按键排序,依次领取当天真实标签的多重集(排序后)。
        于是每天的行业个数、各行业股票数与真图完全相同,而只要当天这批股票不变,谁和谁同组就不变。
        """
        if self.shuffle_mode == 'fixed':
            assert codes is not None, 'fixed 模式需要股票代码'
            seed_mix = (int(self.shuffle_seed) * 1000003) & 0xFFFFFFFF
            idx = [i for i, l in enumerate(labels) if l is not None]
            keys = [zlib.crc32(str(codes[i]).encode()) ^ seed_mix for i in idx]
            order = [idx[j] for j in np.argsort(keys, kind='stable')]
            labs = sorted(labels[i] for i in idx)
            out = list(labels)
            for pos, lab in zip(order, labs):
                out[pos] = lab
            return out
        seed = (int(self.shuffle_seed) * 1000003) ^ zlib.crc32(str(date).encode())
        rng = np.random.default_rng(seed & 0x7FFFFFFF)
        perm = rng.permutation(len(labels))
        return [labels[i] for i in perm]

    def adj_for(self, instruments, date=None, as_tensor=True,
                device=None, **kw):
        """建矩阵的主入口,带缓存(同一天同一批股票只算一次)。"""
        codes = tuple(normalize_code(i) for i in instruments)
        key = (str(date), codes,
               kw.get("self_loop", False), kw.get("row_normalize", False),
               self.shuffle_seed, self.shuffle_mode)
        if key not in self._cache:
            labels = self.industry_of(instruments, date)
            self._cache[key] = self.build_adj(labels, date=date, codes=codes, **kw)
        adj = self._cache[key]

        if as_tensor and _HAS_TORCH:
            t = torch.from_numpy(adj)
            return t.to(device) if device is not None else t
        return adj

    def index_for(self, instruments, date=None, device=None):
        """行业指示分支用:每只股票的行业下标(真实标签,不受 shuffle 影响),查不到的为 n_industries。带缓存。"""
        key = (str(date), tuple(normalize_code(i) for i in instruments))
        if key not in self._index_cache:
            labels = self.industry_of(instruments, date)
            self._index_cache[key] = np.array([self.n_industries if l is None else self.vocab[l] for l in labels], dtype=np.int64)
        t = torch.from_numpy(self._index_cache[key])
        return t.to(device) if device is not None else t

    # ------------------------------------------------------------ mask 过滤
    @staticmethod
    def apply_mask(adj, mask):
        """
        drop_extreme 之后 N -> N',矩阵同步过滤。
        mask: 长度 N 的 bool 张量/数组,True = 保留

        !!! 这一步漏掉不会报错,只会让结果变差。所以带断言。!!!
        """
        n = adj.shape[0]
        assert adj.shape[0] == adj.shape[1], f"adj 不是方阵: {adj.shape}"
        assert len(mask) == n, (
            f"mask 长度 {len(mask)} 与 adj 维度 {n} 对不上。"
            f"多半是 adj 在 drop_extreme 之前建的,但 mask 是之后的。"
        )
        out = adj[mask][:, mask]
        n2 = int(mask.sum())
        assert out.shape == (n2, n2), f"过滤后形状错了: {out.shape} != {(n2, n2)}"
        return out

    # ------------------------------------------------------------ 体检
    def report(self):
        if not self.miss_log:
            print("[IndustryGraph] 所有股票都查到了行业分类。")
            return
        allmiss = set()
        for v in self.miss_log.values():
            allmiss.update(v)
        print(f"[IndustryGraph] 有 {len(allmiss)} 只股票查不到行业(按孤立点处理)")
        print(f"  例: {sorted(allmiss)[:10]}")
        print("  查不到通常是已退市。占比高的话要在论文里说明。")

    # ------------------------------------------------------------ 内部
    @staticmethod
    def _guess(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        return None

    def _guess_industry(self, df, level):
        kw = {1: "一级", 2: "二级", 3: "三级"}[level]
        for c in df.columns:
            if kw in str(c) and ("代码" in str(c) or "名称" in str(c)
                                 or "行业" in str(c)):
                return c
        for c in ["industry_code", "行业代码", "industry_name", "行业名称"]:
            if c in df.columns:
                if self.verbose:
                    print(f"  没有独立的'{kw}'列,使用 '{c}'"
                          f"(若为 6 位数字代码会自动按层级截断)")
                return c
        return None


# ================================================================ 自测
if __name__ == "__main__":
    import os
    import tempfile

    print("=== 用假数据自测(不联网)===\n")

    tmpdir = tempfile.gettempdir()
    fake_path = os.path.join(tmpdir, "_ig_fake.csv")

    fake = pd.DataFrame({
        "股票代码": ["600000", "600036", "601318", "000001",
                     "600519", "000858", "300750", "002594"],
        "行业名称一级": ["银行", "银行", "非银金融", "银行",
                         "食品饮料", "食品饮料", "电力设备", "汽车"],
        "计入日期": ["2005-01-01"] * 8,
    })
    fake.to_csv(fake_path, index=False, encoding="utf-8-sig")

    ig = IndustryGraph(fake_path, level=1)

    # Qlib 风格的股票代码 + 一只查不到的
    insts = ["SH600000", "SH600036", "SH601318", "SZ000001",
             "SH600519", "SZ000858", "SH600001"]
    print(f"\n输入 {len(insts)} 只股票(最后一只是不存在的)")

    adj = ig.adj_for(insts, date="2021-06-30", as_tensor=False)
    print(f"矩阵形状: {adj.shape}")
    print(f"行业标签: {ig.industry_of(insts, '2021-06-30')}")
    print("\n邻接矩阵:")
    print(adj.astype(int))

    # 检查:三家银行应互连
    assert adj[0, 1] == 1 and adj[0, 3] == 1 and adj[1, 3] == 1, "银行没连上"
    assert adj[0, 2] == 0, "银行不该连非银金融"
    assert adj[6].sum() == 0, "查不到的股票应是孤立点"
    assert np.all(np.diag(adj) == 0), "对角线应为 0"
    assert np.allclose(adj, adj.T), "矩阵应对称"
    print("\n[OK] 基础断言全过")

    # mask 过滤:砍掉第 1、3 只
    mask = np.array([True, False, True, False, True, True, True])
    adj2 = IndustryGraph.apply_mask(adj, mask)
    print(f"\nmask 过滤后: {adj.shape} -> {adj2.shape}")
    assert adj2.shape == (5, 5)
    # 过滤后剩 600000(银行) 601318(非银) 600519(食品) 000858(食品) 600001(无)
    assert adj2[0].sum() == 0, "唯一剩下的银行应变孤立点"
    assert adj2[2, 3] == 1, "两只食品饮料应仍相连"
    print("[OK] mask 过滤断言全过")

    # 长度对不上时必须报错
    try:
        IndustryGraph.apply_mask(adj, np.array([True, False]))
        raise SystemExit("[FAIL] 断言没触发!")
    except AssertionError:
        print("[OK] 长度不匹配时正确报错")

    # 行归一化
    adj3 = ig.adj_for(insts, date="2021-06-30", as_tensor=False,
                      row_normalize=True)
    rs = adj3.sum(axis=1)
    assert np.allclose(rs[[0, 1, 3]], 1.0), "有同行的股票行和应为 1"
    assert rs[6] == 0, "孤立点行和应为 0"
    print("[OK] 行归一化断言全过")

    ig.report()

    # ---------- 补测:6 位数字代码按层级截断 ----------
    print("\n=== 数字代码截断自测 ===")
    code_path = os.path.join(tmpdir, "_ig_code.csv")
    pd.DataFrame({
        "股票代码": ["000001", "000001", "600000", "600036", "600519"],
        "计入日期": ["1991-04-03", "2021-07-30", "2005-01-01",
                     "2005-01-01", "2005-01-01"],
        "行业代码": ["440101", "480301", "480101", "480201", "340301"],
    }).to_csv(code_path, index=False, encoding="utf-8-sig")

    ig2 = IndustryGraph(code_path, level=1, verbose=True)
    # 时点对齐:同一只股票不同年份归属不同行业
    assert ig2.industry_of(["SZ000001"], "2015-06-30") == ["44"]
    assert ig2.industry_of(["SZ000001"], "2022-06-30") == ["48"]
    print("[OK] 时点对齐正确(平安银行 2015->44, 2022->48)")

    # 一级下三只银行同组
    a = ig2.adj_for(["SZ000001", "SH600000", "SH600036", "SH600519"],
                    date="2022-06-30", as_tensor=False)
    assert a[0, 1] == 1 and a[0, 2] == 1, "一级下三只银行应互连"
    assert a[0, 3] == 0, "银行不该连食品饮料"
    print("[OK] 一级(前2位)分组正确")

    # 三级下互不相连
    ig3 = IndustryGraph(code_path, level=3, verbose=False)
    b = ig3.adj_for(["SZ000001", "SH600000", "SH600036"],
                    date="2022-06-30", as_tensor=False)
    assert b.sum() == 0, "三级下这三只应互不相连"
    print("[OK] 三级(全6位)分组正确 —— 也说明三级太稀疏,别用")

    for p in (fake_path, code_path):
        try:
            os.remove(p)
        except OSError:
            pass

    print("\n=== 全部通过 ===")
