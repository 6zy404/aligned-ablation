"""
端到端验证脚本(假数据,不碰真实 pkl)。

要证明四件事:
  A. 形状全程正确,训练/验证/预测三条路径都能跑通
  B. λ 有梯度,能被优化器更新
  C. use_graph=False 时,与原版 master.py 的输出【逐位相同】
  D. λ 恰好为 0 时,与原版输出【逐位相同】(证明"从原版行为起步")
  E. adj 漏过滤时断言能抓住
"""
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, '.')


# ---------------------------------------------------------------- 假数据集
class MockTSDataSampler:
    """模仿 Qlib TSDataSampler 的最小接口。"""

    def __init__(self, n_days=12, n_stock_pool=120, T=8, F=222, seed=0):
        rng = np.random.RandomState(seed)
        dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
        pool = [f"SH{600000 + i:06d}" for i in range(n_stock_pool)]

        rows, blocks = [], []
        for d in dates:
            # 每天股票数不同,模拟成分股调整/停牌
            n = rng.randint(int(n_stock_pool * 0.8), n_stock_pool + 1)
            picks = sorted(rng.choice(pool, n, replace=False))
            for p in picks:
                rows.append((p, d))          # 注意:level0=instrument, level1=datetime
            blocks.append(rng.randn(n, T, F).astype(np.float32))

        self.data = np.concatenate(blocks, axis=0)
        self._index = pd.MultiIndex.from_tuples(
            rows, names=["instrument", "datetime"])

    def get_index(self):
        return self._index

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        return self.data[i]


def make_graph(ds, n_ind=6, seed=0):
    """给假数据集造一份行业分类。"""
    from industry_graph import IndustryGraph
    import tempfile, os
    rng = np.random.RandomState(seed)
    insts = ds.get_index().get_level_values("instrument").unique()
    path = os.path.join(tempfile.gettempdir(), "_mock_ind.csv")
    pd.DataFrame({
        "股票代码": [i[2:] for i in insts],
        "计入日期": ["2005-01-01"] * len(insts),
        "行业代码": [f"{rng.randint(10, 10 + n_ind):02d}0101" for _ in insts],
    }).to_csv(path, index=False, encoding="utf-8-sig")
    return IndustryGraph(path, level=1, verbose=False)


CFG = dict(d_feat=158, d_model=64, t_nhead=4, s_nhead=2,
           T_dropout_rate=0.0, S_dropout_rate=0.0,
           gate_input_start_index=158, gate_input_end_index=221,
           beta=5, n_epochs=2, lr=1e-5, GPU=None, seed=0,
           train_stop_loss_thred=0.95, save_path=__import__('tempfile').gettempdir(), save_prefix='test')


def banner(s):
    print("\n" + "=" * 62 + f"\n{s}\n" + "=" * 62)


# ================================================================
banner("A. 三条路径跑通(train / valid / predict)")

from master import MASTERModel
from industry_graph import IndustryGraph

ds_tr = MockTSDataSampler(n_days=10, seed=1)
ds_va = MockTSDataSampler(n_days=5, seed=2)
ig = make_graph(ds_tr)

torch.manual_seed(0)
m = MASTERModel(use_graph=True, industry_graph=ig, **CFG)
m.fit(ds_tr, ds_va)
preds, metrics = m.predict(ds_va)
print(f"预测条数 {len(preds)}, IC {metrics['IC']:.4f}")
print("[OK] 三条路径全部跑通")


# ================================================================
banner("B. λ 有梯度且被更新")

torch.manual_seed(0)
m2 = MASTERModel(use_graph=True, industry_graph=ig, **{**CFG, 'lr': 1e-2})
lam0 = m2.get_lam()
sa = [l for l in m2.model.layers if type(l).__name__ == 'SAttention'][0]

loader = m2._init_data_loader(ds_tr, shuffle=True, drop_last=True)
m2.train_epoch(loader)
lam1 = m2.get_lam()

print(f"λ 初始 {lam0:.6f} -> 训练一轮后 {lam1:.6f}")
print(f"λ 梯度 {sa.lam.grad}")
assert lam0 == 0.0, "λ 必须从 0 起步"
assert sa.lam.grad is not None and sa.lam.grad.abs().item() > 0, "λ 没有梯度!"
assert lam1 != lam0, "λ 没被更新!"
print("[OK] λ 从 0 起步、有梯度、能更新")


# ================================================================
banner("C. use_graph=False 与原版 master.py 逐位相同")

import master_orig

x = torch.randn(30, 8, 222)

torch.manual_seed(123)
new_off = MASTERModel(use_graph=False, **CFG)
torch.manual_seed(123)
old = master_orig.MASTERModel(**CFG)

# 权重对拷(键名应完全一致)
sd_new = new_off.model.state_dict()
sd_old = old.model.state_dict()
print(f"新版键数 {len(sd_new)}, 原版键数 {len(sd_old)}")
assert set(sd_new.keys()) == set(sd_old.keys()), (
    f"键名不一致!\n新版独有: {set(sd_new)-set(sd_old)}\n原版独有: {set(sd_old)-set(sd_new)}")
print("[OK] state_dict 键名与原版完全一致 -> 预训练权重可直接加载")

new_off.model.load_state_dict(sd_old)
new_off.model.eval(); old.model.eval()
with torch.no_grad():
    a = new_off.model(x, None)
    b = old.model(x)
diff = (a - b).abs().max().item()
print(f"最大逐元素差异: {diff:.3e}")
assert diff == 0.0, f"输出不一致! 差异 {diff}"
print("[OK] use_graph=False 输出与原版逐位相同")


# ================================================================
banner("D. λ=0 时与原版逐位相同(证明从原版行为起步)")

torch.manual_seed(123)
new_on = MASTERModel(use_graph=True, **CFG)
sd = {k: v for k, v in sd_old.items()}
sd['layers.3.lam'] = torch.zeros(1)          # λ=0
new_on.model.load_state_dict(sd)
new_on.model.eval()

insts = [f"SH{600000+i:06d}" for i in range(30)]
adj = ig.adj_for(insts, date="2020-06-30")
print(f"adj 形状 {tuple(adj.shape)}, 非零 {int(adj.sum())} 个")
assert adj.sum() > 0, "测试用的 adj 不能是全零,否则这条测试没意义"

with torch.no_grad():
    c = new_on.model(x, adj)
diff2 = (c - b).abs().max().item()
print(f"最大逐元素差异: {diff2:.3e}")
assert diff2 == 0.0, f"λ=0 时输出应与原版相同,实际差异 {diff2}"

# 反证:λ≠0 时必须产生差异,否则说明 adj 根本没接进去
sd['layers.3.lam'] = torch.tensor([0.5])
new_on.model.load_state_dict(sd)
with torch.no_grad():
    d = new_on.model(x, adj)
diff3 = (d - b).abs().max().item()
print(f"λ=0.5 时的差异: {diff3:.3e}  (必须 > 0)")
assert diff3 > 1e-6, "λ=0.5 却没有任何变化 —— adj 没有真正接入注意力!"
print("[OK] λ=0 等价原版,λ≠0 确实改变了输出")


# ================================================================
banner("E. 漏过滤 adj 时断言能抓住")

bad_adj = ig.adj_for([f"SH{600000+i:06d}" for i in range(35)], date="2020-06-30")
try:
    new_on.model(x, bad_adj)          # x 是 30 只,adj 是 35 只
    raise SystemExit("[FAIL] 形状不匹配却没报错!")
except AssertionError as e:
    print(f"正确拦截: {str(e)[:70]}...")

try:
    IndustryGraph.apply_mask(adj, torch.ones(99, dtype=torch.bool))
    raise SystemExit("[FAIL] mask 长度不符却没报错!")
except AssertionError:
    print("正确拦截: mask 长度不符")
print("[OK] 两道断言都有效")


# ================================================================
banner("F. sampler 的日期对齐正确")

loader = m._init_data_loader(ds_tr, shuffle=True, drop_last=True)
sp = loader.sampler
seen = []
for k, data in enumerate(loader):
    n = torch.squeeze(data, 0).shape[0]
    i = sp.batch_order[k]
    assert len(sp.day_insts[i]) == n, f"第 {k} 批 N 不匹配"
    seen.append(sp.day_dates[i])
assert len(set(seen)) == len(seen), "同一天被取了两次"
print(f"共 {len(seen)} 个 batch,日期无重复,N 全部对齐")
print(f"shuffle 生效: 前 5 天顺序 {[str(pd.Timestamp(d).date()) for d in seen[:5]]}")
print("[OK] sampler 对齐正确")

print("\n" + "=" * 62)
print("全部通过")
print("=" * 62)
