"""独立重算：从原始结果文件出发，重新计算 数字台账.md 中的每个数字并逐条比对。
规则：不调用任何原分析脚本（analyze_* / final300 / ens_* / div_* / colas_check 等），计算全部在本文件重写；
期望值按台账原文的小数位数比对，超出四舍五入误差即「不一致」。输出 verify_report.csv。

2026-10-10（611 天切换）：可在 MASTER/（619 天原始文件）或 MASTER/w611/（611 天镜像）下运行，
  cd w611 && python ../verify_all.py
窗口天数从输入（daily_ic 的逐日行数）读出，并断言 MASTER/ 下为 619 天、w611/ 下为 611 天（首日 2020-07-01）。
随窗口变化的各节从当前目录读文件；以下各节一律从本文件所在的 MASTER/ 读原始文件，与 cwd 无关：
  · #24 SWA 及「骨架 SWA 回收集成收益」：SWA 平均权重从未保存，只有 619 天的 swa_RankIC / swa_IC，
    读原始 results_B/base_swa_* 与 results_csi300/base_*，标签注明「619 天」，不与 611 天数字混算；
  · #5–#9 旧协议（experiments.csv）：历史数字，标签注明「历史旧协议」；
  · #10 #11 的测试集 pickle 与权重（原始输入，不随窗口变）：预测全部 619 天，再按窗口取日子算指标。
某节缺输入文件时记一行「缺少文件」并继续其余各节。
2026-10-10（复核者意见）：① 有「缺少文件」行时退出码为 1，「共核对」汇总行末尾加计缺少文件数（repro_check.py 据此判失败）；
  ② 从 cwd 读、由别的脚本产出的文件，逐个在本进程内证明与 cwd 的 daily_ic 同窗口（见「窗口核验」、#42、#43、#50）；
  ③ n_exact 与 #18 的非中心 t 功效对 scipy 左尾 NaN 做保护；④ 集成均值与回测均值一律按 float64 累加。
2026-10-11（611 天台账，审计清单 #68）：期望值全部换成 数字台账.md 的 611 天值；本文件只在 MASTER/w611/ 下运行，
  在 MASTER/ 下拒绝运行——619 天冻结台账（数字台账_619天口径_20261010.md）由 verify_all_619.py（切换前本文件的原样副本）
  在 MASTER/ 下对原始输入核对。仍按 619 天核对、读原始目录的只有：#24 SWA（含「骨架」SWA 回收集成收益）、历史旧协议 #5–#9、
  #4 的 619 天部分与 #40 的 619 天脚注数字（论文 619 脚注引用），标签注明「619 天」。
  新增台账条目的独立重算（从 MASTER/preds/ 的逐股预测或 cwd 的结果文件出发，不读 r3_out/ 的任何输出）：
  #27 #52 窗口事实（测试 / 验证 pickle 的声明起点、start_idx、天数、股票数，补齐日上的图效应与 2020 年起点敏感性）、
  #53 #47(b) 季度检验、逐日 HAC p、集成 DM p、自相关、两池嵌套与季度检验的功效、#56 #47(a) 置信区间与 TOST、
  #57 行业指示分支切换前后、#62 非 CSI300 子集、#65 种子 0–15 偏差的 SD 比区间与连续根最小可检出差；
  另补 #2 #2b 精确法所需种子、#42 三个年度的全部格子、#50 自助结果文件其余各格。
  #10 #18 两行「×1e6」原为 0.5±0.05 的点值检查：#18 改为台账 #18/#65 的有符号点值 −3.8e-7；#10 改为台账 #16 的界「< 1e-6」
  （见该节注释：CPU 重新推理对 GPU 记录之差随运行环境变，MASTER/ 619 天 0.557、w611/ 611 天 0.727，点值 0.5 在两处都不成立）。
  任何一行「不一致」或「缺少文件」时，写出报告后以退出码 1 结束。
2026-10-12（第五轮，SPEC5 3.7）：#42 节的回测另算含初始净值 1 的最大回撤，核对台账 #61 的表 5 十格与 #42 的区间；
  新增 #73（设计阶段种子与正式实验的重叠：experiments.csv 与 cwd 结果文件）、#74（申万行业历史的时间字段与股票日覆盖：
  industry_raw.csv 与 preds/{U}_base.npz，生效记录查找在此重写，不导入 industry_graph.py）、#75（跨机器的臂间耦合：
  preds/csi300_{local_base,base,graph_gat,graph_gat_si}.npz）、#76（图 2 面板 (a) 的子集分布：cwd 结果文件穷举子集）四节，
  均不读 r3_out/ 与 paper_figs.py 的输出；#74 另有一行「信息」（industry_raw.csv 的修改时间，拷贝后会变）。
2026-10-13（第八轮）：#79 节期望值按文献逐篇重核更新（有检验 9 → 10，仅时间序列 4 → 5，表 1 Test 为 none 16 → 15），
  另补离散度与训练次数归组的计数行；新增 #80 节（普通设计 graph_gat − base 的配对 95% t 区间，cwd 结果文件，t 分位手算区间）。
2026-10-13（第九轮，补实验分析计划.md 第 6.1 节）：新增 #81（实验 4 拆分对齐）、#82（实验 5 换主干）两节。新臂从服务器逐日文件
  （MASTER/results_SPLIT300/*_daily.csv、MASTER/results_BB/results_BB{300,800}/daily/*.csv）按日期取 611 天（断言恰 611 天），
  基线臂读 cwd 结果文件（RK）；SD、卡方区间、Pearson、t p、Fisher 区间、精确 Wilcoxon、经典 Pitman–Morgan 检验及其数值求根区间、
  Holm 都在本文件重写，不导入 analyze_split.py / analyze_backbone.py，不读 r3_out/；PASS / CODE.json 的门与两种推理来源之差另列核对行；
  自助区间只能按分析时的抽样方案重做（标签注明）。"""
import itertools, math, os, re, sys
import numpy as np, pandas as pd
from scipy import stats

BS = 'backup_server'
T7 = ['gru158', 'lstm158', 'transformer158', 'gru221', 'lstm221', 'transformer221', 'base']
OUT = []

# 2026-10-10：原始目录（本文件所在的 MASTER/）与当前目录的窗口。只允许在 MASTER/ 或 MASTER/w611/ 下运行。
ROOT = os.path.dirname(os.path.abspath(__file__))
RBS = os.path.join(ROOT, BS)            # 原始 619 天的 backup_server
_cwd = os.path.normcase(os.path.abspath(os.getcwd()))
if _cwd == os.path.normcase(ROOT):   # 2026-10-11：期望值已是 611 天台账值，拒绝在 619 天原始目录上运行
    sys.exit('verify_all.py 只核对 611 天台账，须在 %s 下运行；619 天冻结台账请在 MASTER/ 下运行 verify_all_619.py'
             % os.path.join(ROOT, 'w611'))
elif _cwd == os.path.normcase(os.path.join(ROOT, 'w611')):
    N_EXP, D0_EXP = 611, '2020-07-01'
else:
    sys.exit('verify_all.py 只能在 %s 中运行（当前目录 %s）' % (os.path.join(ROOT, 'w611'), os.getcwd()))


class _sec:
    """2026-10-10：每一节包在 `with _sec(台账号):` 里。某节读不到输入文件（FileNotFoundError）时，
    记一行「缺少文件」并跳过该节余下部分，其余各节照常；其他异常（含断言失败）照常抛出。
    （2026-10-10：有缺少文件行时，全部跑完、写出报告后以退出码 1 结束。）"""
    def __init__(self, item): self.item = item
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if et is not None and issubclass(et, FileNotFoundError):
            OUT.append((self.item, '缺少文件：%s' % (getattr(ev, 'filename', None) or ev), '—', '—', '缺少文件'))
            return True
        return False


def tol_of(exp):
    s = exp.strip().lstrip('+').replace('−', '-')
    if 'e' in s.lower():                                   # 科学计数：按有效数字
        mant, ex = s.lower().split('e'); sig = len(mant.replace('-', '').replace('.', '').lstrip('0'))
        return 0.5 * 10 ** (int(ex) - sig + 1)
    return 0.5 * 10 ** -(len(s.split('.')[1]) if '.' in s else 0)


def chk(item, label, got, exp):
    e = float(exp.replace('−', '-').lstrip('+'))
    ok = abs(got - e) <= tol_of(exp) + 1e-12
    OUT.append((item, label, exp, '%.6g' % got, 'OK' if ok else '**不一致**'))


def chk_range(item, label, got, lo, hi, exp_text):
    OUT.append((item, label, exp_text, '%.6g' % got, 'OK' if lo <= got <= hi else '**不一致**'))


def chk_eq(item, label, got, exp):   # 2026-10-11：非数值事实（日期等）逐字比对
    OUT.append((item, label, str(exp), str(got), 'OK' if str(got) == str(exp) else '**不一致**'))


def res(U, tag, s): return pd.read_csv('%s/results_%s/%s_%d.csv' % (BS, U, tag, s)).iloc[0]


def mat(U, metric): return pd.DataFrame({t: [float(res(U, t, s)[metric]) for s in range(16)] for t in T7})


def n_approx(sd, dd):   # 原脚本所用近似（只计单尾、中心 t）
    return next(n for n in range(3, 5000) if 1 - stats.t.cdf(stats.t.ppf(.975, n - 1) - dd / (sd / math.sqrt(n)), n - 1) >= .8)


def _pow2(tc, df, nc):  # 2026-10-10：双尾非中心 t 功效。scipy 1.17 的 nct.cdf 在 nc 较大时左尾会返回 NaN（且随 nc 末位跳变），
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)   # 原写法把 NaN 当成「未到 80%」，结果随输入末位而变
    assert not np.isnan(up), ('nct 右尾 NaN', tc, df, nc)
    if np.isnan(lo):    # 左尾 ≤ P(T<0) = Φ(−nc)，nc>3 时 <0.0014，可忽略：取 0；并断言取 0 与取上界 Φ(−nc) 的判定相同
        assert nc > 3 and (up >= .8) == (up + stats.norm.cdf(-nc) >= .8), ('nct 左尾 NaN 且不可忽略', tc, df, nc)
        lo = 0.0
    return up + lo


def n_exact(sd, dd):    # 精确：非中心 t，双尾
    for n in range(3, 5000):
        df, tc, nc = n - 1, stats.t.ppf(.975, n - 1), dd / (sd / math.sqrt(n))
        if _pow2(tc, df, nc) >= .8: return n   # 2026-10-10：改用 NaN 安全的 _pow2


def dm_p(d, L=5):
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    g = [np.dot(e[k:], e[:n - k]) / n for k in range(L + 1)]
    lrv = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    return 2 * stats.norm.sf(abs(d.mean() / math.sqrt(lrv / n)))


def welch(x, m2, s2, n2):
    v1, v2 = np.var(x, ddof=1) / len(x), s2 ** 2 / n2
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x) - 1) + v2 ** 2 / (n2 - 1))
    return 2 * stats.t.sf(abs(np.mean(x) - m2) / math.sqrt(v1 + v2), df)


M = {U: mat(U, 'RankIC') for U in ('csi300', 'csi800')}
MI = {U: mat(U, 'IC') for U in ('csi300', 'csi800')}

# 2026-10-10：窗口天数取自输入（逐日 IC 文件 seed 0 的行数与首日），不再写死 619
_g0 = pd.read_csv('%s/daily_ic/csi300_base.csv' % BS); _g0 = _g0[_g0.seed == 0]
N_DAYS, D0 = len(_g0), str(_g0.date.iloc[0])
assert (N_DAYS, D0) == (N_EXP, D0_EXP), '窗口天数/首日 %d/%s 与目录应有的 %d/%s 不符' % (N_DAYS, D0, N_EXP, D0_EXP)
print('窗口：%d 天，首日 %s（当前目录 %s）；SWA 与历史项读原始目录 %s' % (N_DAYS, D0, os.getcwd(), ROOT), flush=True)


def _npz_win(z):   # 2026-10-10：预测 npz 的天数必须等于当前窗口；镜像 npz 另带 dates，再核首日
    assert len(z['cut']) - 1 == N_DAYS and ('dates' not in z.files or (len(z['dates']) == N_DAYS and str(z['dates'][0]) == D0)), \
        'npz 天数 %d 与窗口 %d 不符' % (len(z['cut']) - 1, N_DAYS)


# ---------- 窗口核验（2026-10-10，复核者意见：从 cwd 读、由别的脚本产出的文件，须在本进程内证明与 cwd 的 daily_ic 同窗口）
# · 七个模型的结果文件：逐种子 RankIC、IC 必须等于 cwd 的 daily_ic 逐日均值（1e-9；#20 节另有同一断言，这里提前做，不依赖节的顺序）；
# · 其余结果目录（results_B/B800/S/SI/E/X/D/F 与 results_seedchk）：cwd 下没有它们的逐日文件，改与 MASTER/preds/{U}_{tag}_daily.csv
#   按当前窗口（首日 D0、共 N_DAYS 天）切出的逐日均值比，RankIC 与 IC 都须在 _WIN_TOL 以内。2026-10-10 实测：本窗口内之差
#   MASTER/ 最大 8.5e-7（服务器记录 vs 本机重推断）、w611/ 最大 1e-16；同一文件换成另一窗口，600 个文件中差最小的也有 1.44e-5。
#   故 3e-6 能逐个文件分清 619 / 611，不是放宽已有容差。
# · ens_*_preds.npz 见 _npz_win（天数、首日）与 #42；D_pairs.csv 见 #43；analyze_bootstrap_rates.csv 见 #50。
# 本节只断言、不加报告行；读不到文件时记「缺少文件」行（退出码 1）。
_WIN_TOL = 3e-6
_nwin = 0
for U in ('csi300', 'csi800'):
    with _sec('窗口核验'):
        for t in T7:
            g = pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U, t))
            for s in range(16):
                h = g[g.seed == s]
                assert len(h) == N_DAYS and str(h.date.iloc[0]) == D0 and abs(h.RIC.mean() - M[U][t][s]) < 1e-9 and abs(h.IC.mean() - MI[U][t][s]) < 1e-9, \
                    ('窗口核验：结果文件与 daily_ic 不同窗口', U, t, s)
                _nwin += 1
_WIN_SETS = []
for U, B_, S_, SI_, E_, X_, D_ in (('csi300', 'results_B', 'results_S300', 'results_SI300', 'results_E300', 'results_X300', 'results_D300'),
                                   ('csi800', 'results_B800', 'results_S800', 'results_SI800', 'results_E800', 'results_X800', 'results_D800')):
    for d, ts in ((B_, ('graph_gat', 'graph_gat_rand')), (S_, ('graph_gat_rand1', 'graph_gat_rand2')), (SI_, ('graph_gat_si', 'graph_gat_rand_si')),
                  (E_, ('base_ffn', 'base_ffn_si')), (X_, ('base_ind_si', 'graph_gat_fixed_si')), (D_, ('base_dm',))):
        _WIN_SETS += [(U, '%s/%s' % (BS, d), t, list(range(16))) for t in ts]
_WIN_SETS += [('csi300', BS + '/results_F', 'gru158_Fo%d' % o, list(range(8)) if o == 0 else [0]) for o in range(8)]
_WIN_SETS += [('csi300', 'results_seedchk', 'gru158_seedchk', None)]   # 种子取 seedchk_seeds.txt 加 seed 0
for U, d, t, seeds in _WIN_SETS:
    with _sec('窗口核验'):
        if seeds is None: seeds = [0] + [int(s) for s in open('seedchk_seeds.txt').read().split()]
        g = pd.read_csv(os.path.join(ROOT, 'preds', '%s_%s_daily.csv' % (U, t))); g = g[g.date >= D0]
        for s in seeds:
            h = g[g.seed == s]; r = pd.read_csv('%s/%s_%d.csv' % (d, t, s)).iloc[0]
            assert len(h) == N_DAYS and str(h.date.iloc[0]) == D0 and abs(float(r.RankIC) - h.RIC.mean()) < _WIN_TOL and abs(float(r.IC) - h.IC.mean()) < _WIN_TOL, \
                ('窗口核验：结果文件与当前窗口不符', d, t, s, float(r.RankIC) - h.RIC.mean(), float(r.IC) - h.IC.mean())
            _nwin += 1
print('窗口核验：%d 个结果文件的 RankIC/IC 与当前 %d 天窗口一致' % (_nwin, N_DAYS), flush=True)

# ---------- #17 协议核验（两个股票池）
with _sec('#17'):
    for U in ('csi300', 'csi800'):
        bad = 0
        for t in T7:
            for s in range(16):
                r = res(U, t, s)
                ep = [int(x) for x in re.findall(r'^Epoch (\d+),', open('%s/results_%s/%s_%d.log' % (BS, U, t, s), encoding='utf-8', errors='ignore').read(), re.M)]
                bad += not (r['universe'] == U and int(r['n_epoch']) == 25 and ep == list(range(25)))
        chk('#17', '%s 112 次中协议不符（universe/25 轮/轮次连续）的个数' % U, bad, '0')

# ---------- #1 #13 方差谱
with _sec('#1 #13'):
    # 2026-10-11：611 天台账值（#1：SD 0.00278–0.00451、均值 0.05294–0.06936；#13：0.00265–0.00494（精确 1.86 倍）、0.04808–0.05858）
    for U, item, sd_lo, sd_hi, mu_lo, mu_hi, r_sd, r_mu in (('csi300', '#1', '0.00278', '0.00451', '0.05294', '0.06936', '1.6', '1.3'),
                                                            ('csi800', '#13', '0.00265', '0.00494', '0.04808', '0.05858', '1.86', '1.2')):
        sd, mu = M[U].std(ddof=1), M[U].mean()
        chk(item, '%s 最小 SD' % U, sd.min(), sd_lo); chk(item, '%s 最大 SD' % U, sd.max(), sd_hi)
        chk(item, '%s 最小均值' % U, mu.min(), mu_lo); chk(item, '%s 最大均值' % U, mu.max(), mu_hi)
        chk(item, '%s SD 倍数' % U, sd.max() / sd.min(), r_sd); chk(item, '%s 均值倍数' % U, mu.max() / mu.min(), r_mu)
    chk('#13', 'CSI800 MASTER SD', M['csi800']['base'].std(ddof=1), '0.00494')
    chk('#1', 'CSI300 MASTER 均值', M['csi300']['base'].mean(), '0.06936'); chk('#13', 'CSI800 MASTER 均值', M['csi800']['base'].mean(), '0.05858')

# ---------- #2 #2b 功效表（配对差值 SD）
# 2026-10-11：611 天台账值。EXP2 为近似法（analyze_universe 口径）；EXP2X 为精确非中心 t 法（论文用；此前只打印，现逐格核对）
EXP2 = {'csi300': {0.002: ('10', '83', '48'), 0.004: ('5', '23', '14'), 0.006: ('4', '12', '8'), 0.010: ('3', '6', '4')},
        'csi800': {0.002: ('12', '65', '30'), 0.004: ('5', '18', '9'), 0.006: ('4', '9', '6'), 0.010: ('3', '5', '4')}}
EXP2X = {'csi300': {0.002: ('10', '48', '83'), 0.004: ('5', '14', '23'), 0.006: ('4', '8', '12'), 0.010: ('3', '5', '6')},
         'csi800': {0.002: ('12', '30', '65'), 0.004: ('5', '9', '18'), 0.006: ('4', '6', '10'), 0.010: ('3', '4', '5')}}
EXACT = {}
with _sec('#2 #2b'):
    for U, item in (('csi300', '#2'), ('csi800', '#2b')):
        X = M[U]; dsd, ratio, pr = [], [], []
        for a, b in itertools.combinations(T7, 2):
            s = (X[b] - X[a]).std(ddof=1); dsd.append(s)
            ratio.append(s / ((X[a].std(ddof=1) + X[b].std(ddof=1)) / 2)); pr.append(np.corrcoef(X[a], X[b])[0, 1])
        for dd, (lo, hi, md) in EXP2[U].items():
            na = [n_approx(s, dd) for s in dsd]; ne = [n_exact(s, dd) for s in dsd]
            chk(item, '%s Δ=%.3f 所需种子 最少' % (U, dd), min(na), lo); chk(item, '%s Δ=%.3f 最多' % (U, dd), max(na), hi)
            chk(item, '%s Δ=%.3f 中位' % (U, dd), np.median(na), md)
            EXACT[(U, dd)] = (min(ne), int(np.median(ne)), max(ne))
            xlo, xmd, xhi = EXP2X[U][dd]   # 2026-10-11：精确法（论文用）逐格核对；21 对，中位数为整数
            chk(item, '%s Δ=%.3f 精确法 最少' % (U, dd), min(ne), xlo); chk(item, '%s Δ=%.3f 精确法 中位' % (U, dd), np.median(ne), xmd)
            chk(item, '%s Δ=%.3f 精确法 最多' % (U, dd), max(ne), xhi)
        chk(item, '%s 差值SD/单配置SD 中位' % U, np.median(ratio), '1.20' if U == 'csi300' else '1.00')
        if U == 'csi300':
            chk(item, 'csi300 比值最小', min(ratio), '0.60'); chk(item, 'csi300 比值最大', max(ratio), '1.56')
            chk(item, 'csi300 跨配置 Pearson 均值', np.mean(pr), '0.261')
        else:   # 2026-10-11：台账 #2b 的范围（0.65–1.40）
            chk(item, 'csi800 比值最小', min(ratio), '0.65'); chk(item, 'csi800 比值最大', max(ratio), '1.40')

# ---------- #3 #22 输入维度（RankIC / IC）
with _sec('#3 #22'):   # 2026-10-11：611 天台账值；台账给出的差值与更优个数逐格补齐
    for U, arch, d_exp, n_exp, p_exp in (('csi300', 'transformer', '+0.01037', '16', '4.6e-9'), ('csi300', 'gru', '+0.00145', '9', '0.13'),
                                         ('csi300', 'lstm', '+0.00059', '11', '0.66'), ('csi800', 'transformer', '+0.00598', '15', '3.3e-6'),
                                         ('csi800', 'gru', '-0.00033', '7', '0.70'), ('csi800', 'lstm', '-0.00040', '6', '0.62')):
        a, b = M[U][arch + '221'], M[U][arch + '158']; d = a - b
        if d_exp: chk('#3', '%s %s 221−158 RankIC 差' % (U, arch), d.mean(), d_exp)
        if n_exp: chk('#3', '%s %s 更优个数' % (U, arch), (d > 0).sum(), n_exp)
        chk('#3', '%s %s 配对 t p' % (U, arch), stats.ttest_rel(a, b).pvalue, p_exp)
    chk('#3', 'csi300 transformer Wilcoxon p', stats.wilcoxon(M['csi300']['transformer221'], M['csi300']['transformer158']).pvalue, '3.1e-5')
    for U, arch, d_exp, p_exp in (('csi800', 'transformer', '+0.00078', '0.29'), ('csi800', 'gru', '-0.00200', '0.013'), ('csi300', 'transformer', '+0.00369', '0.00021')):
        a, b = MI[U][arch + '221'], MI[U][arch + '158']
        chk('#22', '%s %s 221−158 IC 差' % (U, arch), (a - b).mean(), d_exp); chk('#22', '%s %s IC 配对 t p' % (U, arch), stats.ttest_rel(a, b).pvalue, p_exp)

# ---------- #4 与作者对齐（直接读 performance.xlsx）
with _sec('#4'):
    X = pd.read_excel('model/performance.xlsx', header=None)
    assert str(X.iloc[10, 0]).startswith('Train & Test on opensource') and X.iloc[12, 3] == 'RankIC' and X.iloc[12, 11] == 'RankIC'
    # 期望值用台账修正后的 0.43 / 0.30（2026-09-15 更新；旧 0.39 / 0.27 是把 xlsx 的 ddof=0 std 当样本 SD 算的，见审计 #27）
    # 2026-10-11：台账 #4 两种窗口都报（决定 4）。611 天部分读 cwd（w611）结果文件；619 天部分（论文脚注）读 MASTER/ 原始
    # results_{U}/base_*，先断言它是原始 619 天逐日 RankIC 的均值，标签注明「619 天」。
    for U, col, m_exp, sd_exp, m611, d611, p611, m619, p619 in (
            ('csi300', 3, '0.06692', '0.00369', '0.06936', '+0.00244', '0.26', '0.06860', '0.43'),
            ('csi800', 11, '0.06075', '0.00410', '0.05858', '-0.00217', '0.36', '0.05832', '0.30')):
        au = X.iloc[13:18, col].astype(float).values
        chk('#4', '%s 作者 5 种子均值（从 xlsx 重算）' % U, au.mean(), m_exp)
        chk('#4', '%s 作者 5 种子 SD（ddof=1）' % U, au.std(ddof=1), sd_exp)
        chk('#4', '%s 本项目 MASTER 均值' % U, M[U]['base'].mean(), m611)
        chk('#4', '%s 本项目 − 作者' % U, M[U]['base'].mean() - au.mean(), d611)
        chk('#4', '%s Welch p（作者 SD 取 ddof=1）' % U, welch(M[U]['base'].values, au.mean(), au.std(ddof=1), 5), p611)
        OUT.append(('#4', '%s xlsx 中 std 行口径' % U, '—', 'xlsx %.6f | ddof=1 %.6f | ddof=0 %.6f' % (float(X.iloc[19, col]), au.std(ddof=1), au.std(ddof=0)), '信息'))
        _b619 = np.array([float(pd.read_csv(os.path.join(RBS, 'results_' + U, 'base_%d.csv' % s)).RankIC.iloc[0]) for s in range(16)])
        _g = pd.read_csv(os.path.join(RBS, 'daily_ic', '%s_base.csv' % U))
        assert all(len(_g[_g.seed == s]) == 619 and abs(_g[_g.seed == s].RIC.mean() - _b619[s]) < 1e-9 for s in range(16)), ('#4：原始 619 天记录', U)
        chk('#4', '%s 本项目 MASTER 均值（619 天，原始文件）' % U, _b619.mean(), m619)
        chk('#4', '%s Welch p（619 天，原始文件）' % U, welch(_b619, au.mean(), au.std(ddof=1), 5), p619)

# ---------- #18 种子 0–15 偏差
with _sec('#18'):
    seeds = [int(s) for s in open('seedchk_seeds.txt').read().split()]
    y = np.array([pd.read_csv('results_seedchk/gru158_seedchk_%d.csv' % s).RankIC.iloc[0] for s in seeds]); x = M['csi300']['gru158'].values
    chk('#18', '随机种子均值', y.mean(), '0.05295'); chk('#18', '随机种子 SD', y.std(ddof=1), '0.00331')   # 2026-10-11：611 天台账值
    chk('#18', '0–15 均值', x.mean(), '0.05508')
    chk('#18', '0–15 SD', x.std(ddof=1), '0.00347'); chk('#18', '均值差', y.mean() - x.mean(), '-0.00213')
    chk('#18', 'Brown-Forsythe p', stats.levene(y, x, center='median').pvalue, '0.82')
    chk('#18', 'Welch p', stats.ttest_ind(y, x, equal_var=False).pvalue, '0.16')
    v1, v2 = x.var(ddof=1) / 16, y.var(ddof=1) / 8; dfw = (v1 + v2) ** 2 / (v1 ** 2 / 15 + v2 ** 2 / 7); h = stats.t.ppf(.975, dfw) * math.sqrt(v1 + v2)
    chk('#18', '95% CI 下限', y.mean() - x.mean() - h, '-0.00524'); chk('#18', '95% CI 上限', y.mean() - x.mean() + h, '+0.00098')
    sp = math.sqrt((15 * x.var(ddof=1) + 7 * y.var(ddof=1)) / 22); df2, tc2 = 22, stats.t.ppf(.975, 22); se1 = math.sqrt(1 / 16 + 1 / 8)
    dmin = next(d for d in np.arange(0.01, 5, 0.001) if _pow2(tc2, df2, d / se1) >= .8)   # 2026-10-10：NaN 安全
    chk('#18', '最小可检出差', dmin * sp, '0.0043')
    # 2026-10-11：原为 |差|×1e6 对 0.5±0.05 的点值检查（619 天服务器记录时恰好约 0.5）。611 天两边都是本机推理，与运行环境无关，
    # 改为台账 #18 / #65 的有符号点值：本机训练 − 服务器训练 = −3.8e-7（×1e6 = −0.38，按两位小数比对）
    chk('#18', '本机 seed 0 − 服务器 seed 0 ×1e6（台账 −3.8e-7）', (pd.read_csv('results_seedchk/gru158_seedchk_0.csv').RankIC.iloc[0] - x[0]) * 1e6, '-0.38')

# ---------- #65 种子 0–15 偏差复核补充（2026-10-11 新增；同 #18 的输入，独立重算 SD 比的 F 区间、方差比 F 检验与连续根最小可检出差）
with _sec('#65'):
    seeds = [int(s) for s in open('seedchk_seeds.txt').read().split()]
    assert len(seeds) == 8 and 0 not in seeds
    y = np.array([pd.read_csv('results_seedchk/gru158_seedchk_%d.csv' % s).RankIC.iloc[0] for s in seeds]); x = M['csi300']['gru158'].values
    F_ = y.var(ddof=1) / x.var(ddof=1)
    chk('#65', 'SD 比（随机 8 个 / 0–15）', math.sqrt(F_), '0.955')
    chk('#65', 'SD 比 95% CI 下（F(7,15)）', math.sqrt(F_ / stats.f.ppf(.975, 7, 15)), '0.526')
    chk('#65', 'SD 比 95% CI 上（F(7,15)）', math.sqrt(F_ / stats.f.ppf(.025, 7, 15)), '2.041')
    chk('#65', '方差比 F 检验 p', 2 * min(stats.f.cdf(F_, 7, 15), stats.f.sf(F_, 7, 15)), '0.95')
    chk('#65', 'Brown–Forsythe p（三位）', stats.levene(y, x, center='median').pvalue, '0.815')
    chk('#65', 'Welch p（六位）', stats.ttest_ind(y, x, equal_var=False).pvalue, '0.164966')
    sp = math.sqrt((15 * x.var(ddof=1) + 7 * y.var(ddof=1)) / 22); tc2 = stats.t.ppf(.975, 22); se1 = math.sqrt(1 / 16 + 1 / 8)
    from scipy import optimize as _opt
    _f = lambda d: _pow2(tc2, 22, d / se1) - .8
    assert _f(0.01) < 0 < _f(5)
    dstd = _opt.brentq(_f, 0.01, 5, xtol=1e-12, rtol=1e-12)   # 功效 = 0.8 的连续根（r3_seedchk 用同一定义，这里独立求）
    chk('#65', '合并 SD', sp, '0.00342'); chk('#65', '标准化最小可检出差（连续根）', dstd, '1.269411')
    chk('#65', '80% 功效最小可检出差（连续根）', dstd * sp, '0.00434')

# ---------- #19 同种子跨配置相关
with _sec('#19'):
    rng = np.random.default_rng(12345)
    for U, m_exp, p_hi in (('csi300', '0.248', 0.0005), ('csi800', '0.500', 0.0005)):   # 2026-10-11：611 天台账（置换 p<0.0005）
        C = M[U].corr(method='spearman').values; iu = np.triu_indices(7, 1); obs = C[iu].mean()
        null = np.array([M[U].apply(lambda c: rng.permutation(c.values)).corr(method='spearman').values[iu].mean() for _ in range(5000)])
        chk('#19', '%s Spearman 21 对均值' % U, obs, m_exp)
        chk_range('#19', '%s 置换 p（5000 次，新随机数）' % U, (null >= obs).mean(), 0, p_hi, '<%.4f' % p_hi)

# ---------- #20 #21 逐日检验
# 2026-10-11：611 天台账 #20 的精确值（两位小数）
EXP20 = {('csi300', 'IC'): ('28.69', '28.21', '7.26'), ('csi300', 'RIC'): ('31.07', '30.24', '8.10'),
         ('csi800', 'IC'): ('22.98', '25.12', '7.38'), ('csi800', 'RIC'): ('40.12', '36.67', '15.95')}
with _sec('#20 #21'):
    for U in ('csi300', 'csi800'):
        D = {t: pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U, t)) for t in T7}
        for t in T7:
            for s in range(16):   # 逐日均值必须等于结果文件记录
                g = D[t][D[t].seed == s]; assert len(g) == N_DAYS and str(g.date.iloc[0]) == D0 and abs(g.RIC.mean() - M[U][t][s]) < 1e-9 and abs(g.IC.mean() - MI[U][t][s]) < 1e-9   # 2026-10-10：619 改为输入窗口天数
        for met in ('IC', 'RIC'):
            pt = pw = pd_ = n = 0
            for t in T7:
                S = {s: D[t][D[t].seed == s][met].values for s in range(16)}
                for a, b in itertools.combinations(range(16), 2):
                    d = S[a] - S[b]; n += 1
                    pt += stats.ttest_1samp(d, 0).pvalue < .05; pw += stats.wilcoxon(d).pvalue < .05; pd_ += dm_p(d) < .05
            e = EXP20[(U, met)]
            chk('#20', '%s %s 朴素逐日 t 误判率%%' % (U, met), 100 * pt / n, e[0]); chk('#20', '%s %s Wilcoxon 误判率%%' % (U, met), 100 * pw / n, e[1])
            chk('#20', '%s %s DM-HAC 误判率%%' % (U, met), 100 * pd_ / n, e[2])
        A, B = D['transformer221'], D['transformer158']
        per = [A[A.seed == s].RIC.values - B[B.seed == s].RIC.values for s in range(16)]
        chk('#21', '%s Transformer 逐种子 DM 显著为正个数' % U, sum(dm_p(d) < .05 and d.mean() > 0 for d in per), '5' if U == 'csi300' else '2')   # 2026-10-11：611 天台账
        chk('#21', '%s Transformer 逐种子 DM(10) 显著为正个数' % U, sum(dm_p(d, 10) < .05 and d.mean() > 0 for d in per), '3' if U == 'csi300' else '2')
        chk('#21', '%s Transformer 逐种子朴素 t 显著为正个数' % U, sum(stats.ttest_1samp(d, 0).pvalue < .05 and d.mean() > 0 for d in per), '10' if U == 'csi300' else '7')

# ---------- #23 F
with _sec('#23'):
    F = lambda o, i: pd.read_csv('%s/results_F/gru158_Fo%d_%d.csv' % (BS, o, i)).iloc[0]
    Ig = pd.DataFrame([F(0, i) for i in range(8)]); Og = pd.DataFrame([F(o, 0) for o in range(8)])
    chk('#23', '(0,0) 与原 seed 0 之差 ×1e9', abs(Ig.RankIC.iloc[0] - M['csi300']['gru158'][0]) * 1e9, '0')
    # 2026-10-11：611 天台账 #23
    for met, e in (('RankIC', ('0.00158', '0.00269', '0.00338', '0.35', '0.07', '1.74', '0.19')), ('IC', ('0.00179', '0.00109', '0.00228', '2.69', '0.54', '13.42', '0.22'))):
        base8 = (M if met == 'RankIC' else MI)['csi300']['gru158'].values[:8]
        vi, vo = Ig[met].var(ddof=1), Og[met].var(ddof=1); r = vi / vo
        chk('#23', '%s 只换初始化 SD' % met, math.sqrt(vi), e[0]); chk('#23', '%s 只换顺序 SD' % met, math.sqrt(vo), e[1])
        chk('#23', '%s 两者同时 SD（seed 0–7）' % met, base8.std(ddof=1), e[2]); chk('#23', '%s 方差比' % met, r, e[3])
        chk('#23', '%s 方差比 CI 下' % met, r / stats.f.ppf(.975, 7, 7), e[4]); chk('#23', '%s 方差比 CI 上' % met, r / stats.f.ppf(.025, 7, 7), e[5])
        chk('#23', '%s F 检验 p' % met, 2 * min(stats.f.cdf(r, 7, 7), stats.f.sf(r, 7, 7)), e[6])
    chk('#23', '初始化组均值', Ig.RankIC.mean(), '0.05991'); chk('#23', '顺序组均值', Og.RankIC.mean(), '0.05768')
    chk('#23', 'seed 0–7 均值', M['csi300']['gru158'][:8].mean(), '0.05531')

# ---------- #24 #25 #26 统一协议重跑
# 2026-10-10：SWA 平均权重从未保存，swa_RankIC / swa_IC 只在 619 天上算过（台账 #24 保持 619 天）。
# #24 一律从 MASTER/ 原始目录读 results_B/base_swa_* 与 results_csi300/base_*（均 619 天），与 cwd 无关，标签注明「619 天」；
# #25 #26 随窗口变，仍从当前目录读。
def _tag_rows(n0, suffix):   # 2026-10-10：给自 n0 行起新增各行的标签加注（619 天 / 历史旧协议）
    OUT[n0:] = [(a, b + suffix, c, d, e) for a, b, c, d, e in OUT[n0:]]


RB619 = lambda d, t: pd.DataFrame([pd.read_csv(os.path.join(RBS, d, '%s_%d.csv' % (t, s))).iloc[0] for s in range(16)])
_n0 = len(OUT)
with _sec('#24'):
    sw, b619 = RB619('results_B', 'base_swa'), RB619('results_csi300', 'base')
    _g = pd.read_csv(os.path.join(RBS, 'daily_ic', 'csi300_base.csv'))   # 防呆：原始 base 记录必须是原始 619 天逐日 RankIC 的均值
    assert all(len(_g[_g.seed == s]) == 619 and abs(_g[_g.seed == s].RIC.mean() - b619.RankIC.values[s]) < 1e-9 for s in range(16))
    base619 = b619.RankIC.values.astype(float)
    chk('#24', 'SWA 最终权重 vs 基线 最大差 ×1e9', np.abs(sw.RankIC.values - base619).max() * 1e9, '0')
    d = sw.swa_RankIC.astype(float).values - sw.RankIC.values
    chk('#24', 'SWA 效应', d.mean(), '+0.00049'); chk('#24', 'SWA 更优个数', (d > 0).sum(), '8')
    chk('#24', 'SWA t p', stats.ttest_1samp(d, 0).pvalue, '0.54'); chk('#24', 'SWA Wilcoxon p', stats.wilcoxon(d).pvalue, '0.98')
    for n, e in ((3, '+0.00177'), (5, '+0.00166'), (8, '+0.00081')): chk('#24', 'SWA 前 %d 种子均值' % n, d[:n].mean(), e)
    di = sw.swa_IC.astype(float).values - sw.IC.values; chk('#24', 'SWA IC 效应', di.mean(), '+0.00164'); chk('#24', 'SWA IC p', stats.ttest_1samp(di, 0).pvalue, '0.094')
_tag_rows(_n0, '（619 天，原始文件）')
with _sec('#25 #26'):
    RB = lambda t: pd.DataFrame([pd.read_csv('%s/results_B/%s_%d.csv' % (BS, t, s)).iloc[0] for s in range(16)])
    gt, rd = RB('graph_gat'), RB('graph_gat_rand')
    base, baseI = M['csi300']['base'].values, MI['csi300']['base'].values
    d = gt.RankIC.values - base   # 2026-10-11：#25 #26 换成 611 天台账值
    chk('#25', 'GAT−基线', d.mean(), '+0.00301'); chk('#25', 'GAT 更优个数', (d > 0).sum(), '13')
    chk('#25', 'GAT t p', stats.ttest_1samp(d, 0).pvalue, '0.11'); chk('#25', 'GAT Wilcoxon p', stats.wilcoxon(d).pvalue, '0.083')
    chk('#25', 'GAT 符号检验 p', stats.binomtest(int((d > 0).sum()), 16).pvalue, '0.021')
    chk('#25', 'GAT 前 3 种子', d[:3].mean(), '+0.00517'); chk('#25', 'GAT 前 5 种子', d[:5].mean(), '+0.00426')
    chk('#25', 'GAT 前 8 种子', d[:8].mean(), '+0.00525')
    dI = gt.IC.values - baseI; chk('#25', 'GAT IC 差', dI.mean(), '+0.00374'); chk('#25', 'GAT IC t p', stats.ttest_1samp(dI, 0).pvalue, '0.018')
    chk('#25', 'GAT IC 更优个数', (dI > 0).sum(), '13'); chk('#25', 'GAT IC Wilcoxon p', stats.wilcoxon(dI).pvalue, '0.021')
    chk('#25', 'GAT 与基线同种子相关', np.corrcoef(gt.RankIC, base)[0, 1], '-0.285')
    chk('#25', 'GAT λ 最小', gt.lam.min(), '0.156'); chk('#25', 'GAT λ 最大', gt.lam.max(), '0.179')
    chk('#25', '按此效应所需种子（近似法）', n_approx(d.std(ddof=1), d.mean()), '47')    # 2026-10-11：619 为「约 70」的区间检查；611 台账为确数 47
    chk('#25', '按此效应所需种子（精确法）', n_exact(d.std(ddof=1), d.mean()), '47')
    d = gt.RankIC.values - rd.RankIC.values
    chk('#26', '真实图−随机图', d.mean(), '+0.00292'); chk('#26', '真>随 个数', (d > 0).sum(), '16')
    chk('#26', '真−随 t p', stats.ttest_1samp(d, 0).pvalue, '1.5e-6'); chk('#26', '真−随 差值 SD', d.std(ddof=1), '0.00153')
    chk('#26', '真−随 Wilcoxon p', stats.wilcoxon(d).pvalue, '3.1e-5')
    chk('#26', '匹配对照按实测效应所需种子（精确法）', n_exact(d.std(ddof=1), d.mean()), '5')
    _dpl = gt.RankIC.values - base
    chk('#26', '普通基线按匹配效应 +0.00292 所需种子（精确法）', n_exact(_dpl.std(ddof=1), d.mean()), '50')
    dI = gt.IC.values - rd.IC.values; chk('#26', '真−随 IC', dI.mean(), '+0.00284'); chk('#26', '真−随 IC p', stats.ttest_1samp(dI, 0).pvalue, '1.8e-6')
    d2 = rd.RankIC.values - base; chk('#26', '随机图−基线', d2.mean(), '+0.00009'); chk('#26', '随−基 p', stats.ttest_1samp(d2, 0).pvalue, '0.96')
    chk('#26', '随−基 更优个数', (d2 > 0).sum(), '8')
    chk('#26', '真−基 差值 SD', (gt.RankIC.values - base).std(ddof=1), '0.00719')
    chk('#26', '真~随 同种子相关', np.corrcoef(gt.RankIC, rd.RankIC)[0, 1], '0.942')
    chk('#26', 'λ 真实图均值', gt.lam.mean(), '0.165'); chk('#26', 'λ 随机图均值', rd.lam.mean(), '0.131')

# ---------- #5–#9 旧协议（experiments.csv，n_epoch==40）
# 2026-10-10：历史数字（旧协议，不随窗口切换），一律读 MASTER/ 原始目录的 experiments.csv，标签注明「历史旧协议」
_n0 = len(OUT)
with _sec('#5–#9'):
    E = pd.read_csv(os.path.join(ROOT, 'experiments.csv')); E = E[E.n_epoch == 40]
    P = E.pivot_table(index='seed', columns='tag', values='RankIC')
    d = (P['graph'] - P['base']).dropna(); chk('#5', '标量图 n=%d 差' % len(d), d.mean(), '+0.00008'); chk('#5', '标量图更优个数', (d > 0).sum(), '3')
    d = (P['graph_gat'] - P['base']).dropna(); chk('#6', '旧 GAT n=%d 差' % len(d), d.mean(), '+0.00233'); chk('#6', '旧 GAT p', stats.ttest_1samp(d, 0).pvalue, '0.147')
    chk('#9', '旧 GAT 前 5 种子', d.values[:5].mean(), '+0.00522'); chk('#9', '旧 GAT 缩水%', (1 - d.mean() / d.values[:5].mean()) * 100, '55')
    Q = P[['base', 'graph_gat', 'graph_gat_rand']].dropna()
    chk('#7', '旧 真−随（共同 %d 种子）' % len(Q), (Q.graph_gat - Q.graph_gat_rand).mean(), '+0.00207')
    chk('#7', '旧 真−随 更优个数', ((Q.graph_gat - Q.graph_gat_rand) > 0).sum(), '7')
    chk('#7', '旧 真−随 p', stats.ttest_1samp(Q.graph_gat - Q.graph_gat_rand, 0).pvalue, '0.17')
    chk('#7', '旧 真−基', (Q.graph_gat - Q.base).mean(), '+0.00440'); chk('#7', '旧 随−基', (Q.graph_gat_rand - Q.base).mean(), '+0.00233')
    chk('#7', '旧 真~随 相关', np.corrcoef(Q.graph_gat, Q.graph_gat_rand)[0, 1], '0.663')
    S = E[E.tag == 'base_swa'].sort_values('seed'); ds = (pd.to_numeric(S.swa_RankIC) - S.RankIC).values
    chk('#8', '旧 SWA 效应', ds.mean(), '+0.00099'); chk('#8', '旧 SWA p', stats.ttest_1samp(ds, 0).pvalue, '0.105')
    chk('#9', '旧 SWA 前 3 种子', ds[:3].mean(), '+0.00302'); chk('#9', '旧 SWA 缩水%', (1 - ds.mean() / ds[:3].mean()) * 100, '67')
    chk('#9', '旧 SWA n=3 功效分析所需种子', n_approx(ds[:3].std(ddof=1), ds[:3].mean()), '5')
    chk('#9', '旧 SWA n=16 功效分析所需种子', n_approx(ds.std(ddof=1), ds.mean()), '45')
_tag_rows(_n0, '（历史旧协议，原始文件）')

# ---------- #10 #11 集成与多样性（重新预测；scipy 独立实现 RankIC）
# 2026-10-10：测试集 pickle 与权重是原始输入，从 MASTER/ 原始目录读（w611/ 下没有 data/ 与权重）。qlib 连同 06-17..06-30
# 的回看补齐日一起预测，故 days 恒为 619 天；#10 #11 只在当前窗口（首日 D0，共 N_DAYS 天）的日子上算。
# 「骨架 SWA 回收集成收益」：分子是 619 天的 SWA 效应，分母也一律取全部 619 天上的集成提升，不与 611 天混算。
with _sec('#10 #11'):
    import torch
    from master import MASTERModel
    import pickle
    dl = pickle.load(open(os.path.join(ROOT, 'data/opensource/csi300_dl_test.pkl'), 'rb'))
    mm = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
                     gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                     train_stop_loss_thred=0.95, save_path='model', save_prefix='x', use_graph=False)
    _ldr = mm._init_data_loader(dl, shuffle=False, drop_last=False)
    days = [(torch.squeeze(b, 0)[:, :, 0:-1].float(), torch.squeeze(b, 0)[:, -1, -1].numpy()) for b in _ldr]
    _ddates = [str(pd.Timestamp(x).date()) for x in _ldr.sampler.day_dates]   # 与 batch 严格对齐的日期
    W = [k for k, x in enumerate(_ddates) if x >= D0]                           # 当前窗口内的日子
    assert len(days) == len(_ddates) == 619 and len(W) == N_DAYS and _ddates[W[0]] == D0 and W[-1] == len(days) - 1, (len(days), len(W), _ddates[W[0]])


    def sp_day(p, l):
        ok = ~(np.isnan(p) | np.isnan(l)); return stats.spearmanr(p[ok], l[ok])[0]


    Pd = []
    for s in range(16):
        mm.load_param(os.path.join(RBS, 'model', 'csi300_opensource_base_%d.pkl' % s)); mm.model.eval()
        with torch.no_grad(): Pd.append([mm.model(f.to(mm.device), None).cpu().numpy().ravel() for f, _ in days])
        print('  预测 seed %d' % s, flush=True)
    R1 = np.array([[sp_day(Pd[s][k], days[k][1]) for k in range(len(days))] for s in range(16)])   # 逐种子逐日（全部 619 天）
    single = R1[:, W].mean(1)
    # 2026-10-11（审计清单 #68 的容差决定）：此行原为 0.5±0.05 的点值检查，但它量的是「本机 CPU 重新推理」与记录之差，随运行环境
    # （CPU 线程数、BLAS）变：MASTER/ 619 天对服务器记录 0.557、w611/ 611 天对本机 GPU 推理记录 0.727（内部复核记录），
    # 点值 0.5 在两处都不成立。台账对此只有界：#16「逐种子 RankIC 与服务器记录差 <1e-6」。故改为界检查 [0, 1)（×1e6），
    # 即台账的「< 1e-6」；比原点值宽，但原点值本身不是台账值，也不随窗口不变。
    _mx10 = np.abs(single - M['csi300']['base'].values).max() * 1e6
    chk_range('#10', '单模型 CPU 重算 vs 记录 最大差 ×1e6（台账 #16：<1e-6）', _mx10, 0, 1 - 1e-12, '<1')
    ens = [np.mean([Pd[s][k] for s in range(16)], 0, dtype=np.float64) for k in range(len(days))]   # 2026-10-10：float32 预测按 float64 累加
    rk = [np.mean([pd.Series(Pd[s][k]).rank(pct=True).values for s in range(16)], 0) for k in range(len(days))]
    Re = np.array([sp_day(ens[k], days[k][1]) for k in range(len(days))]); Rr = np.array([sp_day(rk[k], days[k][1]) for k in range(len(days))])
    e16, r16 = Re[W].mean(), Rr[W].mean()
    # 2026-10-11：611 天台账 #10 #11
    chk('#10', '16 模型集成 RankIC', e16, '0.07815'); chk('#10', '集成提升', e16 - single.mean(), '+0.00879')
    chk('#10', '集成提升 %', (e16 / single.mean() - 1) * 100, '12.7'); chk('#10', '秩归一化集成提升', r16 - single.mean(), '+0.00853')
    chk('#10', '秩归一化集成 RankIC', r16, '0.07789'); chk('#10', '秩归一化集成提升 %', (r16 / single.mean() - 1) * 100, '12.3')
    pair = [np.nanmean([stats.spearmanr(Pd[i][k], Pd[j][k])[0] for k in W]) for i, j in itertools.combinations(range(16), 2)]
    chk('#11', '两两预测秩相关均值', np.mean(pair), '0.7247'); chk('#11', '最小', min(pair), '0.5294'); chk('#11', '最大', max(pair), '0.8016')
    _sw = RB619('results_B', 'base_swa')   # 619 天
    swa_share = (_sw.swa_RankIC.astype(float).values - _sw.RankIC.values).mean() / (Re.mean() - R1.mean(1).mean()) * 100
    chk('骨架', 'SWA 回收集成收益 %（619 天，原始文件）', swa_share, '6')

# ---------- #34 CSI800 随机图对照（独立重算：直接读结果文件，不用 analyze_B800.py）
with _sec('#34'):
    b8 = pd.DataFrame([res('csi800', 'base', s) for s in range(16)])
    g8 = pd.DataFrame([pd.read_csv('%s/results_B800/graph_gat_%d.csv' % (BS, s)).iloc[0] for s in range(16)])
    r8 = pd.DataFrame([pd.read_csv('%s/results_B800/graph_gat_rand_%d.csv' % (BS, s)).iloc[0] for s in range(16)])
    d34 = g8.RankIC.values.astype(float) - r8.RankIC.values.astype(float)
    p34 = g8.RankIC.values.astype(float) - b8.RankIC.values.astype(float)
    # 2026-10-11：611 天台账 #34
    chk('#34', 'CSI800 真−随 均值', d34.mean(), '+0.00308')
    chk('#34', 'CSI800 真−随 更优个数', (d34 > 0).sum(), '16')
    chk('#34', 'CSI800 真−随 t p', stats.ttest_1samp(d34, 0).pvalue, '6.0e-8')
    chk('#34', 'CSI800 真−随 差值 SD', d34.std(ddof=1), '0.00125')
    chk('#34', 'CSI800 真 vs 随 同种子相关', np.corrcoef(g8.RankIC.astype(float), r8.RankIC.astype(float))[0, 1], '0.984')
    chk('#34', 'CSI800 真−MASTER 均值', p34.mean(), '+0.00247')
    chk('#34', 'CSI800 真−MASTER 更优个数', (p34 > 0).sum(), '10')
    chk('#34', 'CSI800 真−MASTER t p', stats.ttest_1samp(p34, 0).pvalue, '0.12')
    chk('#34', 'CSI800 随−MASTER 均值', (r8.RankIC.values.astype(float) - b8.RankIC.values.astype(float)).mean(), '-0.00061')
    chk('#34', 'CSI800 匹配对照所需种子', n_exact(d34.std(ddof=1), d34.mean()), '4')
    chk('#34', 'CSI800 对普通基线所需种子', n_exact(p34.std(ddof=1), d34.mean()), '32')
    chk('#34', 'CSI800 门控 λ 真实图', g8.lam.astype(float).mean(), '0.1540')
    chk('#34', 'CSI800 门控 λ 随机图', r8.lam.astype(float).mean(), '0.1356')

# ---------- #32 #35 集成对比（独立重算：从 ens_compare*_preds.npz 用 pandas 的 spearman，
#            而 ens_compare.py 用的是 numpy 手写秩相关 —— 两套实现互相印证）
with _sec('#32 #35'):
    # 2026-10-11：611 天台账 #32 #35；另核 k=16 集成逐日 DM-HAC（lag 5）p（真−随 / 真−MASTER / 随−MASTER）
    for U_, npz_, exp_, dm_exp in (('csi300', 'ens_compare_preds.npz', ('#32', '0.07815', '0.08235', '0.07864', '+0.00371', '+0.00420'), ('0.056', '0.062', '0.72')),
                                   ('csi800', 'ens_compare_csi800_preds.npz', ('#35', '0.06705', '0.06964', '0.06619', '+0.00345', '+0.00259'), ('0.045', '0.21', '0.42'))):
        z_ = np.load(npz_); lab_, cut_ = z_['labels'], z_['cut']; _npz_win(z_)
        dys_ = list(zip(cut_[:-1], cut_[1:]))
        # 2026-10-11：先存 k=16 集成的逐日 RankIC（逐日 DM 要用），全窗口均值即原 ric_ 的值（同一 pandas spearman，逐日求均值）
        dly_ = {g: np.array([pd.Series(z_[g].mean(0, dtype=np.float64)[a:b]).corr(pd.Series(lab_[a:b]), method='spearman') for a, b in dys_])
                for g in ('base', 'real', 'rand')}   # 2026-10-10：集成均值显式 float64 累加
        e_ = {g: float(np.mean(v)) for g, v in dly_.items()}
        it_ = exp_[0]
        chk(it_, '%s k=16 集成 MASTER' % U_, e_['base'], exp_[1])
        chk(it_, '%s k=16 集成 真实图' % U_, e_['real'], exp_[2])
        chk(it_, '%s k=16 集成 随机图' % U_, e_['rand'], exp_[3])
        chk(it_, '%s k=16 真−随' % U_, e_['real'] - e_['rand'], exp_[4])
        chk(it_, '%s k=16 真−MASTER' % U_, e_['real'] - e_['base'], exp_[5])
        for (ga_, gb_, nm_), pe_ in zip((('real', 'rand', '真−随'), ('real', 'base', '真−MASTER'), ('rand', 'base', '随−MASTER')), dm_exp):
            chk(it_, '%s k=16 %s 逐日 DM-HAC(5) p' % (U_, nm_), dm_p(dly_[ga_] - dly_[gb_]), pe_)

# ---------- #36 简易组合回测（独立重算：pandas nlargest 选股，paper_backtest.py 用的是 numpy argsort）
with _sec('#36'):
    # 2026-10-11：611 天台账 #36（相位 0，123 期）
    for U_, npz_, exp_ in (('csi300', 'ens_compare_preds.npz', ('24.98', '28.30', '25.53', '+2.77')),       # 2026-09-24 按 #46 修正口径
                           ('csi800', 'ens_compare_csi800_preds.npz', ('14.73', '17.43', '15.03', '+2.40'))):
        z_ = np.load(npz_); lab_, cut_ = z_['labels'].astype(np.float64), z_['cut']; _npz_win(z_)   # 2026-10-10：float32 标签转 float64，回测均值按 float64 累加
        dys_ = list(zip(cut_[:-1], cut_[1:]))[::5]
        def ann_(pr):
            rs = []
            for a, b in dys_:   # 2026-09-24：先在全部股票里选，选中后收益缺失按当日均值计（不再先 dropna，审计清单 #44）
                df_ = pd.DataFrame({'p': pr[a:b], 'y': lab_[a:b]})
                mu_ = df_.y.mean()
                rs.append(df_.nlargest(30, 'p').y.fillna(mu_).mean() - mu_)
            return float((np.prod(1 + np.asarray(rs)) ** (252 / 5 / len(rs)) - 1) * 100)
        assert len(dys_) == 123, ('#36：611 天相位 0 应为 123 期', len(dys_))   # 2026-10-11
        v_ = {g: np.array([ann_(z_[g][s]) for s in range(16)]) for g in ('base', 'real', 'rand')}   # 2026-10-11：留逐种子值做配对检验
        m_ = {g: v.mean() for g, v in v_.items()}
        chk('#36', '%s 回测 MASTER 年化超额%%' % U_, m_['base'], exp_[0])
        chk('#36', '%s 回测 真实图 年化超额%%' % U_, m_['real'], exp_[1])
        chk('#36', '%s 回测 随机图 年化超额%%' % U_, m_['rand'], exp_[2])
        chk('#36', '%s 回测 真−随 年化超额差 pp' % U_, m_['real'] - m_['rand'], exp_[3])
        # 2026-10-11：台账 #36 的配对 t p 与差值（真−随 / 真−MASTER / 随−MASTER）
        for (ga_, gb_, nm_), (de_, ne_, pe_) in zip((('real', 'rand', '真−随'), ('real', 'base', '真−MASTER'), ('rand', 'base', '随−MASTER')),
                                                  {'csi300': (('+2.77', '12', '0.0032'), ('+3.31', '12', '0.038'), ('+0.54', '11', '0.77')),
                                                   'csi800': (('+2.40', '14', '0.00043'), ('+2.70', '11', '0.14'), ('+0.31', '9', '0.86'))}[U_]):
            dd_ = v_[ga_] - v_[gb_]
            if nm_ != '真−随': chk('#36', '%s 回测 %s 年化超额差 pp' % (U_, nm_), dd_.mean(), de_)
            chk('#36', '%s 回测 %s 为正个数' % (U_, nm_), (dd_ > 0).sum(), ne_)
            chk('#36', '%s 回测 %s t p' % (U_, nm_), stats.ttest_1samp(dd_, 0).pvalue, pe_)

# ---------- #37 分池配对检验与图一子集分布（独立重算：t 检验用公式手算，不调 scipy.ttest；子集用 itertools 穷举）
def _t2(d):   # 双侧单样本 t 检验 p 值（手算）
    n = len(d); t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    return 2 * stats.t.sf(abs(t), n - 1)
RK = lambda U_, d_, tag_: np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (BS, d_, tag_, s_)).RankIC.iloc[0]) for s_ in range(16)])
with _sec('#37'):
    # 2026-10-11：611 天台账 #37
    for U_, rb_, e_ in (('csi300', 'results_B', ('1.5e-06', '1.91', '+0.00211', '+0.00374', '0.202', '0.047')),
                        ('csi800', 'results_B800', ('6.0e-08', '2.47', '+0.00242', '+0.00375', '0.221', '0.050'))):
        gr_, rn_, bs_ = RK(U_, rb_, 'graph_gat'), RK(U_, rb_, 'graph_gat_rand'), RK(U_, 'results_' + U_, 'base')
        dm_, dp_ = gr_ - rn_, gr_ - bs_
        ci_ = stats.t.interval(0.95, 15, loc=dm_.mean(), scale=dm_.std(ddof=1) / 4)
        chk('#37', '%s 真−随 t 检验 p（手算）' % U_, _t2(dm_), e_[0])
        chk('#37', '%s 真−随 效应量 dz' % U_, dm_.mean() / dm_.std(ddof=1), e_[1])
        chk('#37', '%s 真−随 95%%CI 下限' % U_, ci_[0], e_[2])
        chk('#37', '%s 真−随 95%%CI 上限' % U_, ci_[1], e_[3])
        sub3_ = np.array([dp_[list(c_)].mean() for c_ in itertools.combinations(range(16), 3)])
        sub8_ = np.array([dp_[list(c_)].mean() for c_ in itertools.combinations(range(16), 8)])
        chk('#37', '%s 真−MASTER n=3 子集为负比例' % U_, (sub3_ < 0).mean(), e_[4])
        chk('#37', '%s 真−MASTER n=8 子集为负比例' % U_, (sub8_ < 0).mean(), e_[5])
        chk('#37', '%s 真−随 n=3 子集为负比例' % U_, (np.array([dm_[list(c_)].mean() for c_ in itertools.combinations(range(16), 3)]) < 0).mean(), '0')
        chk('#37', '%s 子集均值的平均 = 全体均值（无偏）' % U_, sub3_.mean() - dp_.mean(), '0.0000000')
        chk('#37', '%s 真−MASTER 效应量 dz' % U_, dp_.mean() / dp_.std(ddof=1), '0.42' if U_ == 'csi300' else '0.41')   # 2026-10-11
    a3_, a8_ = RK('csi300', 'results_B', 'graph_gat') - RK('csi300', 'results_B', 'graph_gat_rand'), RK('csi800', 'results_B800', 'graph_gat') - RK('csi800', 'results_B800', 'graph_gat_rand')
    chk('#37', '两池合并 32 个 均值', np.r_[a3_, a8_].mean(), '+0.00300')
    chk('#37', '两池合并 32 个 t 检验 p（手算）', _t2(np.r_[a3_, a8_]), '1.7e-13')
    chk('#37', '两池效应差 Welch p', stats.ttest_ind(a3_, a8_, equal_var=False).pvalue, '0.75')

# ---------- #39 换打乱种子重新训练（独立重算：直接读结果文件）
with _sec('#39'):
    # 2026-10-11：611 天台账 #39。CSI800 随1−随42 的 p 台账只写「均不显著」，按 p ≥ 0.05 核对（见下）
    for U_, rb_, e_ in (('csi300', 'results_B', ('+0.00264', '16', '4.8e-06', '+0.00303', '16', '+0.00028', '0.0073')),
                        ('csi800', 'results_B800', ('+0.00312', '16', '7.5e-08', '+0.00312', '16', '-0.00004', None))):
        gr_ = RK(U_, rb_, 'graph_gat'); rs_ = 'results_S' + U_[3:]
        r1_, r2_, r42_ = RK(U_, rs_, 'graph_gat_rand1'), RK(U_, rs_, 'graph_gat_rand2'), RK(U_, rb_, 'graph_gat_rand')
        chk('#39', '%s 真−随(打乱种子1) 均值' % U_, (gr_ - r1_).mean(), e_[0])
        chk('#39', '%s 真−随(打乱种子1) 更优个数' % U_, ((gr_ - r1_) > 0).sum(), e_[1])
        chk('#39', '%s 真−随(打乱种子1) t 检验 p（手算）' % U_, _t2(gr_ - r1_), e_[2])
        chk('#39', '%s 真−随(打乱种子2) 均值' % U_, (gr_ - r2_).mean(), e_[3])
        chk('#39', '%s 真−随(打乱种子2) 更优个数' % U_, ((gr_ - r2_) > 0).sum(), e_[4])
        chk('#39', '%s 随1−随42 均值' % U_, (r1_ - r42_).mean(), e_[5])
        if e_[6] is not None:
            chk('#39', '%s 随1−随42 t 检验 p（手算）' % U_, _t2(r1_ - r42_), e_[6])
        else:
            chk_range('#39', '%s 随1−随42 t 检验 p（手算；台账：不显著）' % U_, _t2(r1_ - r42_), 0.05, 1.0, '≥0.05')
        chk('#39', '%s 三个随机图在同一种子上的 SD 平均' % U_, np.vstack([r42_, r1_, r2_]).std(axis=0, ddof=1).mean(),
            '0.00031' if U_ == 'csi300' else '0.00018')
        chk('#39', '%s 真−随(打乱种子2) t 检验 p（手算）' % U_, _t2(gr_ - r2_), '1.6e-06' if U_ == 'csi300' else '8.2e-08')   # 2026-10-11
        chk('#39', '%s 真−随 三个打乱种子平均' % U_, (gr_ - (r42_ + r1_ + r2_) / 3).mean(), '+0.00286' if U_ == 'csi300' else '+0.00311')
        # 台账 #39 CSI800 三个值「−0.00004 / −0.00004 / +0.00000」依次为 1−42、2−42、2−1（2−1 = (2−42) − (1−42)，只有这样相容）
        chk('#39', '%s 随2−随1 均值' % U_, (r2_ - r1_).mean(), '-0.00039' if U_ == 'csi300' else '+0.00000')
        chk('#39', '%s 随2−随42 均值' % U_, (r2_ - r42_).mean(), '-0.00011' if U_ == 'csi300' else '-0.00004')

# ---------- #40 共享初始化（独立重算：直接读结果文件，t 检验手算）
with _sec('#40'):   # 2026-10-11：611 天台账 #40（另补 Wilcoxon、95% CI、dz、打乱图_si 的个数与 p、真实图_si − 打乱图_si）
    for U_, e_ in (('csi300', ('+0.00292', '16', '1.0e-08', '0.00103', '0.974', '-0.00022', '4', '+0.00236', '+0.00347', '2.82', '6', '0.17', '+0.00314', '5.4e-09')),
                   ('csi800', ('+0.00330', '16', '5.1e-10', '0.00094', '0.983', '-0.00009', '3', '+0.00280', '+0.00380', '3.50', '8', '0.48', '+0.00339', '1.7e-09'))):
        si_ = RK(U_, 'results_SI' + U_[3:], 'graph_gat_si'); rsi_ = RK(U_, 'results_SI' + U_[3:], 'graph_gat_rand_si')
        bs_ = RK(U_, 'results_' + U_, 'base'); d_ = si_ - bs_
        chk('#40', '%s 真实图_si−MASTER 均值' % U_, d_.mean(), e_[0])
        chk('#40', '%s 真实图_si−MASTER 更优个数' % U_, (d_ > 0).sum(), e_[1])
        chk('#40', '%s 真实图_si−MASTER t 检验 p（手算）' % U_, _t2(d_), e_[2])
        chk('#40', '%s 真实图_si−MASTER 差值 SD' % U_, d_.std(ddof=1), e_[3])
        chk('#40', '%s 真实图_si vs MASTER 同种子相关' % U_, np.corrcoef(si_, bs_)[0, 1], e_[4])
        chk('#40', '%s 随机图_si−MASTER 均值' % U_, (rsi_ - bs_).mean(), e_[5])
        chk('#40', '%s 真实图_si−MASTER 按实测效应所需种子' % U_, n_exact(d_.std(ddof=1), d_.mean()), e_[6])
        ci_ = stats.t.interval(0.95, 15, loc=d_.mean(), scale=d_.std(ddof=1) / 4)
        chk('#40', '%s 真实图_si−MASTER 95%%CI 下限' % U_, ci_[0], e_[7]); chk('#40', '%s 真实图_si−MASTER 95%%CI 上限' % U_, ci_[1], e_[8])
        chk('#40', '%s 真实图_si−MASTER 效应量 dz' % U_, d_.mean() / d_.std(ddof=1), e_[9])
        chk('#40', '%s 真实图_si−MASTER Wilcoxon p' % U_, stats.wilcoxon(d_).pvalue, '3.1e-5')
        chk('#40', '%s 随机图_si−MASTER 为正个数' % U_, ((rsi_ - bs_) > 0).sum(), e_[10])
        chk('#40', '%s 随机图_si−MASTER t 检验 p（手算）' % U_, _t2(rsi_ - bs_), e_[11])
        chk('#40', '%s 真实图_si−随机图_si 均值' % U_, (si_ - rsi_).mean(), e_[12])
        chk('#40', '%s 真实图_si−随机图_si 为正个数' % U_, ((si_ - rsi_) > 0).sum(), '16')
        chk('#40', '%s 真实图_si−随机图_si t 检验 p（手算）' % U_, _t2(si_ - rsi_), e_[13])
# 2026-10-11：#40 的 619 天脚注数字（论文 619 脚注引用：+0.00251 / +0.00273，p=8.5e-8 / 4.5e-9），读 MASTER/ 原始结果文件；
# 先断言它们是 MASTER/preds 逐日 RankIC 在全部 619 天上的均值（服务器记录对本机推理，_WIN_TOL 以内），标签注明「619 天」
_n0 = len(OUT)
with _sec('#40'):
    for U_, m_e, p_e in (('csi300', '+0.00251', '8.5e-08'), ('csi800', '+0.00273', '4.5e-09')):
        v_ = {}
        for t_, d_ in (('graph_gat_si', 'results_SI' + U_[3:]), ('base', 'results_' + U_)):
            v_[t_] = np.array([float(pd.read_csv(os.path.join(RBS, d_, '%s_%d.csv' % (t_, s))).RankIC.iloc[0]) for s in range(16)])
            g_ = pd.read_csv(os.path.join(ROOT, 'preds', '%s_%s_daily.csv' % (U_, t_)))
            r_ = np.array([g_[g_.seed == s].RIC.mean() for s in range(16)])
            assert all((g_.seed == s).sum() == 619 for s in range(16)) and np.abs(r_ - v_[t_]).max() < _WIN_TOL, ('#40 619：原始记录不是 619 天', U_, t_)
        d_ = v_['graph_gat_si'] - v_['base']
        chk('#40', '%s 真实图_si−MASTER 均值' % U_, d_.mean(), m_e); chk('#40', '%s 真实图_si−MASTER t 检验 p（手算）' % U_, _t2(d_), p_e)
_tag_rows(_n0, '（619 天脚注，原始文件）')

# ---------- #41 共享初始化的集成与回测（独立重算：pandas spearman / nlargest，ens_si.py 用 numpy 手写）
with _sec('#41'):
    # 2026-10-11：611 天台账 #41。集成部分另核随机图_si 与三对的逐日 DM-HAC(5) p；回测部分另核随机图_si 与三对的为正个数、t / Wilcoxon p、差值 SD
    for U_, suf_, e_ in (('csi300', '', ('0.08200', '+0.00384', '27.34', '+2.36')),       # 回测两项按 #46 修正口径
                         ('csi800', '_csi800', ('0.07093', '+0.00389', '17.64', '+2.92'))):
        zo_ = np.load('ens_compare%s_preds.npz' % suf_); zn_ = np.load('ens_si%s_preds.npz' % suf_)
        lab_, cut_ = zo_['labels'].astype(np.float64), zo_['cut']; _npz_win(zo_); _npz_win(zn_)   # 2026-10-10：标签转 float64（回测均值 float64 累加；秩不变）
        assert np.array_equal(cut_, zn_['cut']) and np.array_equal(np.nan_to_num(lab_), np.nan_to_num(zn_['labels']))
        dys_ = list(zip(cut_[:-1], cut_[1:]))
        _f64 = lambda P: P.mean(0, dtype=np.float64)   # 2026-10-10：集成均值显式 float64 累加
        _dly = lambda pr: np.array([pd.Series(pr[a:b]).corr(pd.Series(lab_[a:b]), method='spearman') for a, b in dys_])
        E41_ = {'base': _dly(_f64(zo_['base'])), 'real_si': _dly(_f64(zn_['real_si'])), 'rand_si': _dly(_f64(zn_['rand_si']))}
        chk('#41', '%s k=16 集成 真实图_si' % U_, E41_['real_si'].mean(), e_[0])
        chk('#41', '%s k=16 真实图_si−MASTER' % U_, E41_['real_si'].mean() - E41_['base'].mean(), e_[1])
        for (ga_, gb_, nm_), (me_, pe_) in zip((('rand_si', None, '集成 随机图_si'), ('real_si', 'rand_si', '真实图_si−随机图_si'),
                                                ('rand_si', 'base', '随机图_si−MASTER'), ('real_si', 'base', '真实图_si−MASTER')),
                                               {'csi300': (('0.07796', None), ('+0.00403', '0.043'), ('-0.00019', '0.40'), (None, '0.051')),
                                                'csi800': (('0.06699', None), ('+0.00394', '0.031'), ('-0.00006', '0.67'), (None, '0.033'))}[U_]):
            if gb_ is None:
                chk('#41', '%s k=16 %s' % (U_, nm_), E41_[ga_].mean(), me_); continue
            if me_ is not None: chk('#41', '%s k=16 %s' % (U_, nm_), E41_[ga_].mean() - E41_[gb_].mean(), me_)
            chk('#41', '%s k=16 %s 逐日 DM-HAC(5) p' % (U_, nm_), dm_p(E41_[ga_] - E41_[gb_]), pe_)
            chk('#41', '%s k=16 %s 更优天数' % (U_, nm_), int((E41_[ga_] - E41_[gb_] > 0).sum()),
                {('csi300', 'real_si'): {'rand_si': '345', 'base': '337'}, ('csi800', 'real_si'): {'rand_si': '350', 'base': '348'},
                 ('csi300', 'rand_si'): {'base': '295'}, ('csi800', 'rand_si'): {'base': '317'}}[(U_, ga_)][gb_])
        pick_ = list(zip(cut_[:-1], cut_[1:]))[::5]
        def ann2_(pr):
            rs_ = []
            for a, b in pick_:   # 同上：先选后看收益，缺失按当日均值计
                df_ = pd.DataFrame({'p': pr[a:b], 'y': lab_[a:b]})
                mu_ = df_.y.mean()
                rs_.append(df_.nlargest(30, 'p').y.fillna(mu_).mean() - mu_)
            return float((np.prod(1 + np.asarray(rs_)) ** (252 / 5 / len(rs_)) - 1) * 100)
        si_bt_ = np.array([ann2_(zn_['real_si'][s_]) for s_ in range(16)])
        bs_bt_ = np.array([ann2_(zo_['base'][s_]) for s_ in range(16)])
        rs_bt_ = np.array([ann2_(zn_['rand_si'][s_]) for s_ in range(16)])   # 2026-10-11
        chk('#41', '%s 回测 真实图_si 年化超额%%' % U_, si_bt_.mean(), e_[2])
        chk('#41', '%s 回测 真实图_si−MASTER pp' % U_, (si_bt_ - bs_bt_).mean(), e_[3])
        chk('#41', '%s 回测 随机图_si 年化超额%%' % U_, rs_bt_.mean(), '24.90' if U_ == 'csi300' else '14.34')
        for (a_, b_, nm_), (de_, ne_, pt_, pw_, sd_) in zip(((si_bt_, bs_bt_, '真实图_si−MASTER'), (si_bt_, rs_bt_, '真实图_si−随机图_si'), (rs_bt_, bs_bt_, '随机图_si−MASTER')),
                                                         {'csi300': ((None, '14', '0.0031', '0.0092', '2.69'), ('+2.45', '13', '0.0015', '0.0017', '2.54'), ('-0.08', '6', '0.81', '0.78', '1.38')),
                                                          'csi800': ((None, '13', '0.010', '0.011', '3.97'), ('+3.30', '14', '0.0028', '0.0017', '3.71'), ('-0.39', '7', '0.37', '0.35', '1.67'))}[U_]):
            dd_ = a_ - b_
            if de_ is not None: chk('#41', '%s 回测 %s pp' % (U_, nm_), dd_.mean(), de_)
            chk('#41', '%s 回测 %s 为正个数' % (U_, nm_), (dd_ > 0).sum(), ne_)
            chk('#41', '%s 回测 %s t p' % (U_, nm_), stats.ttest_1samp(dd_, 0).pvalue, pt_)
            chk('#41', '%s 回测 %s Wilcoxon p' % (U_, nm_), stats.wilcoxon(dd_).pvalue, pw_)
            chk('#41', '%s 回测 %s 差值 SD pp' % (U_, nm_), dd_.std(ddof=1), sd_)

# ---------- #42 #43 稳健性、成本、校正、参数量（独立重算：不调用 paper_robust.py / review_fix.py）
import pickle as _pk
_P42NET = []   # 2026-10-11：两池净 10 / 20bp 差的 t p
_DD61 = []     # 2026-10-12：表 5 十格最大回撤（%），台账 #61 #42
with _sec('#42'):
    # 2026-10-11：611 天台账 #42（相位 0，123 期）。e42_：换手 MASTER / 真实图_si，MASTER 净 10bp / 20bp，真实图_si 净 10bp / 20bp，
    # 年化差，净 10bp / 20bp 差，夏普 MASTER / 真实图_si / 差；Y42_：三个年度的 RankIC 差（均值、为正个数、t p）与年化超额差（pp、t p）
    for U_, suf_, e42_ in (('csi300', '', ('74.3', '73.9', '15.97', '7.60', '18.21', '9.72', '2.36', '2.24', '2.12', '2.06', '2.21', '+0.15', '13', '0.0099',
                                           '-0.37', '0.088')),   # 回测按 #46 修正口径
                           ('csi800', '_csi800', ('83.1', '82.7', '5.51', '-2.98', '8.24', '-0.43', '2.92', '2.73', '2.55', '1.21', '1.38', '+0.17', '12', '0.048',
                                                  '-0.39', '0.0051'))):
        Y42_ = {'csi300': {2020: ('+0.00330', '14', '4.8e-5', '+0.01', '1.0'), 2021: ('-0.00230', '1', '8.3e-5', '+1.31', '0.31'),
                           2022: ('+0.00795', '16', '2.7e-10', '+3.76', '0.014')},
                'csi800': {2020: ('-0.00081', '4', '0.056', '-3.94', '0.073'), 2021: ('+0.00309', '16', '1.2e-7', '+3.32', '0.060'),
                           2022: ('+0.00565', '16', '2.3e-11', '+0.85', '0.57')}}[U_]
        z1_, z2_ = np.load('ens_compare%s_preds.npz' % suf_), np.load('ens_si%s_preds.npz' % suf_)
        lab_, cut_ = z1_['labels'].astype(np.float64), z1_['cut']   # 2026-10-10：float32 标签转 float64，回测均值按 float64 累加（秩不变）
        dys_ = list(zip(cut_[:-1], cut_[1:]))
        # 2026-10-10：z2_（ens_si）与 z1_（ens_compare）必须逐日逐股对齐：cut、标签相同；镜像 npz 另核股票代码与日期。
        # 此前只靠 #41 的断言，#41 缺文件时会被跳过。
        assert np.array_equal(z2_['cut'], cut_) and np.array_equal(z2_['labels'], z1_['labels'], equal_nan=True), '#42：ens_si 与 ens_compare 的 cut/标签不一致'
        assert ('inst' in z1_.files) == ('inst' in z2_.files) == ('dates' in z1_.files) == ('dates' in z2_.files)
        if 'inst' in z1_.files:
            assert np.array_equal(z2_['inst'], z1_['inst']) and np.array_equal(z2_['dates'], z1_['dates']), '#42：ens_si 与 ens_compare 的股票代码/日期不一致'
        if 'inst' in z1_.files:   # 2026-10-10：w611 镜像的 npz 已切到窗口（cut 从 0 重新起算），日期与股票代码随 npz 给出，
            ins_ = np.asarray(z1_['inst']); ddt_ = pd.DatetimeIndex(pd.to_datetime(z1_['dates']))   # 完整测试集 pickle 的索引对不上位
        else:                     # 原始 619 天 npz：照旧从测试集 pickle 取
            ix_ = _pk.load(open('data/opensource/%s_dl_test.pkl' % U_, 'rb')).get_index()
            dt_ = pd.DatetimeIndex(pd.to_datetime(np.asarray(ix_.get_level_values('datetime'))))
            ins_ = np.asarray(ix_.get_level_values('instrument'))
            ddt_ = pd.DatetimeIndex([dt_[a] for a, _ in dys_])
        assert len(ins_) == len(lab_) and len(ddt_) == N_DAYS and str(ddt_[0].date()) == D0, (len(ins_), len(lab_), len(ddt_), ddt_[0])
        _npz_win(z1_); _npz_win(z2_)
        pick_ = dys_[::5]
        assert len(pick_) == 123, ('#42：611 天相位 0 应为 123 期', len(pick_))   # 2026-10-11
        def bt_(pr, pk_=pick_, full_=True):   # 回测：pandas 选股，换手率用持仓集合
            ex_, tv_, prev_ = [], [], None
            for a, b in pk_:   # 同上：先选后看收益，缺失按当日均值计
                df_ = pd.DataFrame({'p': pr[a:b], 'y': lab_[a:b], 'i': ins_[a:b]})
                mu_ = df_.y.mean()
                top_ = df_.nlargest(30, 'p')
                ex_.append(top_.y.fillna(mu_).mean() - mu_)
                cur_ = set(top_.i); tv_.append(1.0 if prev_ is None else len(cur_ - prev_) / 30); prev_ = cur_
            ex_ = np.asarray(ex_); tv_ = np.asarray(tv_)
            ann_ = lambda v: float(np.prod(1 + v) ** (50.4 / len(v)) - 1)
            if not full_: return ann_(ex_)
            # 2026-10-11：另返回净 20bp 与夏普（对超额，按 50.4 期年化，ddof=1；与台账 #42 同口径，不扣无风险利率）
            # 2026-10-12（第五轮，台账 #61）：另返回最大回撤，累乘超额含初始净值 1（论文表 5 的 MDD 列）
            eq_ = np.concatenate(([1.0], np.cumprod(1 + ex_)))
            return (ann_(ex_), float(np.mean(tv_[1:])), ann_(ex_ - 2 * 10e-4 * tv_), ann_(ex_ - 2 * 20e-4 * tv_),
                    float(ex_.mean() / ex_.std(ddof=1) * np.sqrt(50.4)), float((eq_ / np.maximum.accumulate(eq_) - 1).min()))
        Bb_ = np.array([bt_(z1_['base'][s]) for s in range(16)]); Bs_ = np.array([bt_(z2_['real_si'][s]) for s in range(16)])   # [16, 6]
        # 2026-10-12（第五轮，台账 #61）：表 5 十格最大回撤（16 种子均值，%），另三组（真实图、打乱图、打乱图_si）也在此回测
        Br_, Bn_, Bq_ = (np.array([bt_(z_[k_][s]) for s in range(16)]) for z_, k_ in ((z1_, 'real'), (z1_, 'rand'), (z2_, 'rand_si')))
        for nm_, X_, e_ in zip(('MASTER', '真实图', '打乱图', '真实图_si', '打乱图_si'), (Bb_, Br_, Bn_, Bs_, Bq_),
                               ('-10.24', '-10.63', '-11.36', '-9.76', '-9.97') if U_ == 'csi300' else ('-10.68', '-10.69', '-11.60', '-9.26', '-10.59')):
            chk('#61', '%s %s 最大回撤（含初始净值 1，%%）' % (U_, nm_), 100 * X_[:, 5].mean(), e_); _DD61.append(100 * X_[:, 5].mean())
        if U_ == 'csi800':
            chk('#61', 'csi800 MASTER 最大回撤（含初始净值 1，%，三位）', 100 * Bb_[:, 5].mean(), '-10.679')
        chk('#42', '%s 换手率（单边，%%）' % U_, 100 * Bb_[:, 1].mean(), e42_[0])
        chk('#42', '%s 真实图_si 换手率（单边，%%）' % U_, 100 * Bs_[:, 1].mean(), e42_[1])
        chk('#42', '%s MASTER 净超额 10bp（%%）' % U_, 100 * Bb_[:, 2].mean(), e42_[2])
        chk('#42', '%s MASTER 净超额 20bp（%%）' % U_, 100 * Bb_[:, 3].mean(), e42_[3])
        chk('#42', '%s 真实图_si 净超额 10bp（%%）' % U_, 100 * Bs_[:, 2].mean(), e42_[4])
        chk('#42', '%s 真实图_si 净超额 20bp（%%）' % U_, 100 * Bs_[:, 3].mean(), e42_[5])
        si_bt_, bs_bt_ = Bs_[:, 0], Bb_[:, 0]
        chk('#42', '%s 真实图_si−MASTER 年化差 pp' % U_, 100 * (si_bt_ - bs_bt_).mean(), e42_[6])
        chk('#42', '%s 真实图_si−MASTER 净 10bp 差 pp' % U_, 100 * (Bs_[:, 2] - Bb_[:, 2]).mean(), e42_[7])
        chk('#42', '%s 真实图_si−MASTER 净 20bp 差 pp' % U_, 100 * (Bs_[:, 3] - Bb_[:, 3]).mean(), e42_[8])
        for k_ in (2, 3):   # 台账：净超额差 p 0.0022–0.0093（两池 × 10 / 20bp 四个 p 的最小与最大，节末核对）
            _P42NET.append(stats.ttest_1samp(Bs_[:, k_] - Bb_[:, k_], 0).pvalue)
        chk('#42', '%s 真实图_si−MASTER 净 20bp 差 为正个数' % U_, ((Bs_[:, 3] - Bb_[:, 3]) > 0).sum(), '14' if U_ == 'csi300' else '13')
        chk('#42', '%s MASTER 夏普' % U_, Bb_[:, 4].mean(), e42_[9]); chk('#42', '%s 真实图_si 夏普' % U_, Bs_[:, 4].mean(), e42_[10])
        dsh_ = Bs_[:, 4] - Bb_[:, 4]
        chk('#42', '%s 夏普差' % U_, dsh_.mean(), e42_[11]); chk('#42', '%s 夏普差 为正个数' % U_, (dsh_ > 0).sum(), e42_[12])
        chk('#42', '%s 夏普差 t p' % U_, stats.ttest_1samp(dsh_, 0).pvalue, e42_[13])
        dtv_ = 100 * (Bs_[:, 1] - Bb_[:, 1])
        chk('#42', '%s 换手差 pp' % U_, dtv_.mean(), e42_[14]); chk('#42', '%s 换手差 t p' % U_, stats.ttest_1samp(dtv_, 0).pvalue, e42_[15])
        if U_ == 'csi800': chk('#42', 'csi800 换手差 为正个数', (dtv_ > 0).sum(), '4')
        LRq_ = [(lambda y: (~np.isnan(y), stats.rankdata(y[~np.isnan(y)])))(lab_[a:b]) for a, b in dys_]
        dr_ = lambda p: np.array([np.corrcoef(stats.rankdata(p[a:b][v]), ly)[0, 1] for (a, b), (v, ly) in zip(dys_, LRq_)])
        Db_ = np.array([dr_(z1_['base'][s]) for s in range(16)]); Ds_ = np.array([dr_(z2_['real_si'][s]) for s in range(16)])
        # 2026-10-10：窗口核验——两个 npz 的逐种子逐日 RankIC 在窗口上的均值，须等于 cwd 结果文件（MASTER 基线、results_SI 真实图_si）
        assert np.abs(Db_.mean(1) - M[U_]['base'].values).max() < _WIN_TOL and \
            np.abs(Ds_.mean(1) - RK(U_, 'results_SI' + U_[3:], 'graph_gat_si')).max() < _WIN_TOL, '#42：npz 与结果文件不同窗口'
        # 2026-10-11：三个年度全部核对（611 天：2020 年为 07-01..12-31，126 天）；年化超额差按 paper_robust 的口径，
        # 每年从该年第一个测试日起每 5 日一期重新起算
        assert (ddt_.year == 2020).sum() == 126, ('#42：611 天的 2020 年应为 126 天', (ddt_.year == 2020).sum())
        for y_ in (2020, 2021, 2022):
            sel_ = np.flatnonzero(ddt_.year == y_); ye_ = Y42_[y_]
            dr_y = Ds_[:, sel_].mean(1) - Db_[:, sel_].mean(1)
            chk('#42', '%s %d 年 真实图_si−MASTER RankIC 差' % (U_, y_), dr_y.mean(), ye_[0])
            chk('#42', '%s %d 年 RankIC 差 为正个数' % (U_, y_), (dr_y > 0).sum(), ye_[1])
            chk('#42', '%s %d 年 RankIC 差 t p' % (U_, y_), stats.ttest_1samp(dr_y, 0).pvalue, ye_[2])
            pky_ = [dys_[i] for i in sel_[::5]]
            dby_ = 100 * np.array([bt_(z2_['real_si'][s], pky_, False) - bt_(z1_['base'][s], pky_, False) for s in range(16)])
            chk('#42', '%s %d 年 年化超额差 pp' % (U_, y_), dby_.mean(), ye_[3])
            chk('#42', '%s %d 年 年化超额差 t p' % (U_, y_), stats.ttest_1samp(dby_, 0).pvalue, ye_[4])
            if (U_, y_) in (('csi300', 2020), ('csi800', 2020)):
                chk('#42', '%s %d 年 年化超额差 为正个数' % (U_, y_), (dby_ > 0).sum(), '8' if U_ == 'csi300' else '4')
    chk('#42', '两池 净 10/20bp 差 t p 最小', min(_P42NET), '0.0022'); chk('#42', '两池 净 10/20bp 差 t p 最大', max(_P42NET), '0.0093')
    # 2026-10-12（第五轮）：台账 #42「最大回撤 −9.3% ~ −11.6%（含初始净值 1）」——表 5 十格的最小与最大
    chk('#42', '表 5 十格最大回撤（含初始净值 1，%） 最深', min(_DD61), '-11.6'); chk('#42', '表 5 十格最大回撤（含初始净值 1，%） 最浅', max(_DD61), '-9.3')

with _sec('#43'):
    Dp_ = pd.read_csv('D_pairs.csv')
    # 2026-10-10：窗口核验——D_pairs.csv 由 analyze_D.py 产出。逐行用 cwd 的 daily_ic 在本进程重算 diff、p_t、p_dm 并断言相等，
    # 证明它与当前窗口同源（过时的 619 天副本留在 w611/ 里会在这里报错，而不是悄悄对上 619 天台账）。
    _dpk = {(r.universe, r.metric, r.tag, int(r.a), int(r.b)): (r.diff, r.p_t, r.p_dm) for r in Dp_.itertuples(index=False)}
    assert len(Dp_) == len(_dpk) == 2 * 2 * len(T7) * 120, ('D_pairs.csv 行数', len(Dp_))
    for U_ in ('csi300', 'csi800'):
        for t_ in T7:
            df_ = pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U_, t_))
            for met_ in ('IC', 'RIC'):
                S_ = {s: df_[df_.seed == s][met_].values for s in range(16)}
                assert all(len(v) == N_DAYS for v in S_.values())
                for a_, b_ in itertools.combinations(range(16), 2):
                    d_ = S_[a_] - S_[b_]; f_ = _dpk[(U_, met_, t_, a_, b_)]
                    assert abs(d_.mean() - f_[0]) < 1e-12 and abs(stats.ttest_1samp(d_, 0).pvalue - f_[1]) < 1e-9 and abs(dm_p(d_) - f_[2]) < 1e-9, \
                        ('#43：D_pairs.csv 与 cwd 的 daily_ic 不同窗口', U_, met_, t_, a_, b_)
    # 2026-10-11：611 天台账 #43 / #20（精确值两位小数）
    for U_, met_, col_, exp_ in (('csi300', 'RIC', 'p_t', '31.07'), ('csi800', 'RIC', 'p_t', '40.12'),
                                 ('csi300', 'RIC', 'p_dm', '8.10'), ('csi800', 'RIC', 'p_dm', '15.95'),
                                 ('csi300', 'IC', 'p_t', '28.69'), ('csi800', 'IC', 'p_t', '22.98'),
                                 ('csi300', 'IC', 'p_dm', '7.26'), ('csi800', 'IC', 'p_dm', '7.38')):
        g_ = Dp_[(Dp_.universe == U_) & (Dp_.metric == met_)]
        chk('#43', '%s %s %s 误判率（%%）' % (U_, met_, col_), 100 * (g_[col_] < 0.05).mean(), exp_)
        chk('#43', '%s %s 比较对数' % (U_, met_), len(g_), '840')

def _holm(ps_):
    o_ = np.argsort(ps_); adj_ = np.empty(len(ps_)); run_ = 0.0
    for i_, k_ in enumerate(o_):
        run_ = max(run_, (len(ps_) - i_) * ps_[k_]); adj_[k_] = min(run_, 1.0)
    return adj_
_rk = lambda U_, d_, t_: np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (BS, d_, t_, s)).RankIC.iloc[0]) for s in range(16)])
with _sec('#43'):
    _ps = []
    for U_, rb_ in (('csi300', 'results_B'), ('csi800', 'results_B800')):
        g_, r_, b_ = _rk(U_, rb_, 'graph_gat'), _rk(U_, rb_, 'graph_gat_rand'), _rk(U_, 'results_' + U_, 'base')
        si_, rsi_ = _rk(U_, 'results_SI' + U_[3:], 'graph_gat_si'), _rk(U_, 'results_SI' + U_[3:], 'graph_gat_rand_si')
        _ps += [stats.ttest_1samp(g_ - r_, 0).pvalue, stats.ttest_1samp(si_ - b_, 0).pvalue, stats.ttest_1samp(rsi_ - b_, 0).pvalue]
    _h = _holm(np.array(_ps))
    chk('#43', 'Holm 后 CSI300 真实图−打乱图 p', _h[0], '4.5e-06')   # 2026-10-11：611 天台账 #43
    chk('#43', 'Holm 后 CSI300 真实图_si−MASTER p', _h[1], '5.0e-08')
    chk('#43', 'Holm 后 CSI800 真实图_si−MASTER p', _h[4], '3.0e-09')
    chk('#43', 'RankIC 家族 Holm 后显著个数', (_h < 0.05).sum(), '4')
    chk('#43', 'CSI800 真实图−打乱图 原始 p', _ps[3], '6.0e-08')
    chk('#43', 'CSI300 打乱图_si−MASTER 原始 p', _ps[2], '0.17'); chk('#43', 'CSI800 打乱图_si−MASTER 原始 p', _ps[5], '0.48')

# ---------- #44 纯容量模块（独立重算：直接读结果文件，t 检验手算）
with _sec('#44'):
    _ffn_si = _rk('csi300', 'results_E300', 'base_ffn_si'); _ffn = _rk('csi300', 'results_E300', 'base_ffn')
    _b300 = _rk('csi300', 'results_csi300', 'base')
    chk('#44', '纯容量_si−MASTER 均值', (_ffn_si - _b300).mean(), '+0.00017')   # 2026-10-11：611 天台账 #44
    chk('#44', '纯容量_si−MASTER 差值 SD', (_ffn_si - _b300).std(ddof=1), '0.00064')
    chk('#44', '纯容量_si−MASTER t 检验 p（手算）', _t2(_ffn_si - _b300), '0.30')
    chk('#44', '纯容量_si vs MASTER 同种子相关', np.corrcoef(_ffn_si, _b300)[0, 1], '0.991')
    chk('#44', '纯容量−MASTER 差值 SD（不对齐）', (_ffn - _b300).std(ddof=1), '0.00637')
    chk('#44', '纯容量 vs MASTER 同种子相关（不对齐）', np.corrcoef(_ffn, _b300)[0, 1], '-0.043')
    chk('#44', '纯容量−MASTER 均值（不对齐）', (_ffn - _b300).mean(), '+0.00086')
    chk('#44', '纯容量−MASTER t 检验 p（不对齐，手算）', _t2(_ffn - _b300), '0.60')

# ---------- #45 纯容量模块 CSI800（独立重算）
with _sec('#45'):
    _f8s = _rk('csi800', 'results_E800', 'base_ffn_si'); _f8 = _rk('csi800', 'results_E800', 'base_ffn'); _b800 = _rk('csi800', 'results_csi800', 'base')
    chk('#45', 'CSI800 纯容量_si−MASTER 均值', (_f8s - _b800).mean(), '-0.00018')
    chk('#45', 'CSI800 纯容量_si−MASTER 差值 SD', (_f8s - _b800).std(ddof=1), '0.00062')
    chk('#45', 'CSI800 纯容量_si−MASTER t 检验 p（手算）', _t2(_f8s - _b800), '0.27')
    chk('#45', 'CSI800 纯容量_si vs MASTER 同种子相关', np.corrcoef(_f8s, _b800)[0, 1], '0.993')
    chk('#45', 'CSI800 纯容量−MASTER 差值 SD（不对齐）', (_f8 - _b800).std(ddof=1), '0.00537')   # 2026-10-11：611 天台账 #45
    chk('#45', 'CSI800 纯容量 vs MASTER 同种子相关（不对齐）', np.corrcoef(_f8, _b800)[0, 1], '0.530')
    chk('#45', 'CSI800 纯容量−MASTER 均值（不对齐）', (_f8 - _b800).mean(), '-0.00042')
    chk('#45', 'CSI800 纯容量−MASTER t 检验 p（不对齐，手算）', _t2(_f8 - _b800), '0.76')

# ---------- #49 行业指示分支、固定随机分组（独立重算：直接读结果文件）
with _sec('#49'):
    # 2026-10-11：611 天台账 #49
    for _U, _e in (('csi300', dict(ind='-0.00160', ind_sd='0.00035', ind_pos='0', gi='+0.00452', fx='+0.00009', fx_sd='0.00063', fx_p='0.58', gf='+0.00283', fr='+0.00031', fr_p='0.0087',
                                   ind_p='1.1e-11', ind_r='0.998', gi_p='3.9e-11', fx_pos='8', gf_p='1.9e-08', fr_pos='12', m_ind='0.06776', m_fx='0.06945')),
                   ('csi800', dict(ind='-0.00076', ind_sd='0.00036', ind_pos='0', gi='+0.00406', fx='-0.00017', fx_sd='0.00053', fx_p='0.21', gf='+0.00347', fr='-0.00008', fr_p='0.29',
                                   ind_p='4.1e-07', ind_r='0.997', gi_p='7.6e-10', fx_pos='6', gf_p='5.0e-09', fr_pos='5', m_ind='0.05782', m_fx='0.05841'))):
        _X = 'results_X' + _U[3:]; _SI = 'results_SI' + _U[3:]
        _bx = _rk(_U, 'results_' + _U, 'base'); _ind = _rk(_U, _X, 'base_ind_si'); _fx = _rk(_U, _X, 'graph_gat_fixed_si')
        _gs = _rk(_U, _SI, 'graph_gat_si'); _rs = _rk(_U, _SI, 'graph_gat_rand_si')
        chk('#49', _U + ' 行业指示_si−MASTER 均值', (_ind - _bx).mean(), _e['ind'])
        chk('#49', _U + ' 行业指示_si−MASTER 差值 SD', (_ind - _bx).std(ddof=1), _e['ind_sd'])
        chk('#49', _U + ' 行业指示_si−MASTER 为正个数', int(((_ind - _bx) > 0).sum()), _e['ind_pos'])
        chk('#49', _U + ' 真实图_si−行业指示_si 均值', (_gs - _ind).mean(), _e['gi'])
        chk('#49', _U + ' 固定分组_si−MASTER 均值', (_fx - _bx).mean(), _e['fx'])
        chk('#49', _U + ' 固定分组_si−MASTER 差值 SD', (_fx - _bx).std(ddof=1), _e['fx_sd'])
        chk('#49', _U + ' 固定分组_si−MASTER t 检验 p（手算）', _t2(_fx - _bx), _e['fx_p'])
        chk('#49', _U + ' 真实图_si−固定分组_si 均值', (_gs - _fx).mean(), _e['gf'])
        chk('#49', _U + ' 固定分组_si−打乱图_si 均值', (_fx - _rs).mean(), _e['fr'])
        chk('#49', _U + ' 固定分组_si−打乱图_si t 检验 p（手算）', _t2(_fx - _rs), _e['fr_p'])
        # 2026-10-11：台账 #49 其余各格
        chk('#49', _U + ' 行业指示_si−MASTER t 检验 p（手算）', _t2(_ind - _bx), _e['ind_p'])
        chk('#49', _U + ' 行业指示_si vs MASTER 同种子相关', np.corrcoef(_ind, _bx)[0, 1], _e['ind_r'])
        chk('#49', _U + ' 真实图_si−行业指示_si t 检验 p（手算）', _t2(_gs - _ind), _e['gi_p'])
        chk('#49', _U + ' 真实图_si−行业指示_si 为正个数', ((_gs - _ind) > 0).sum(), '16')
        chk('#49', _U + ' 固定分组_si−MASTER 为正个数', ((_fx - _bx) > 0).sum(), _e['fx_pos'])
        chk('#49', _U + ' 真实图_si−固定分组_si t 检验 p（手算）', _t2(_gs - _fx), _e['gf_p'])
        chk('#49', _U + ' 固定分组_si−打乱图_si 为正个数', ((_fx - _rs) > 0).sum(), _e['fr_pos'])
        chk('#49', _U + ' 行业指示_si 均值', _ind.mean(), _e['m_ind']); chk('#49', _U + ' 固定分组_si 均值', _fx.mean(), _e['m_fx'])

# ---------- #51 行业内去均值输入（独立重算：直接读结果文件）
with _sec('#51'):
    for _U, _e in (('csi300', ('-0.02850', '0.00488', '0.029', '+0.03141')), ('csi800', ('-0.01275', '0.00420', '0.727', '+0.01605'))):   # 2026-10-11：611 天台账 #51
        _bx = _rk(_U, 'results_' + _U, 'base'); _dm = _rk(_U, 'results_D' + _U[3:], 'base_dm'); _gs = _rk(_U, 'results_SI' + _U[3:], 'graph_gat_si')
        chk('#51', _U + ' 去均值−MASTER 均值', (_dm - _bx).mean(), _e[0])
        chk('#51', _U + ' 去均值−MASTER 差值 SD', (_dm - _bx).std(ddof=1), _e[1])
        chk('#51', _U + ' 去均值−MASTER 为正个数', int(((_dm - _bx) > 0).sum()), '0')
        chk('#51', _U + ' 去均值 vs MASTER 同种子相关', np.corrcoef(_dm, _bx)[0, 1], _e[2])
        chk('#51', _U + ' 真实图_si−去均值 均值', (_gs - _dm).mean(), _e[3])
        # 2026-10-11：台账 #51 其余各格（去均值组均值与 SD、t p、对行业指示_si、代价 / 对齐图增益的倍数）
        _ind = _rk(_U, 'results_X' + _U[3:], 'base_ind_si')
        _e2 = {'csi300': ('0.04086', '0.00199', '3.2e-13', '-0.02689', '9.8'), 'csi800': ('0.04583', '0.00607', '3.7e-09', '-0.01199', '3.9')}[_U]
        chk('#51', _U + ' 去均值 均值', _dm.mean(), _e2[0]); chk('#51', _U + ' 去均值 SD', _dm.std(ddof=1), _e2[1])
        chk('#51', _U + ' 去均值−MASTER t 检验 p（手算）', _t2(_dm - _bx), _e2[2])
        chk('#51', _U + ' 去均值−行业指示_si 均值', (_dm - _ind).mean(), _e2[3])
        chk('#51', _U + ' 去均值代价 / 对齐图增益（倍）', -(_dm - _bx).mean() / (_gs - _bx).mean(), _e2[4])

# ---------- #50 逐日检验的真实水平（独立重算：对 csi800 RIC 的 840 对重做 L=10 分块自助，B=999，固定种子；其余读结果文件核对）
with _sec('#50'):
    _bs = pd.read_csv('analyze_bootstrap_rates.csv')
    # 2026-10-10：窗口核验——该文件由 analyze_bootstrap.py 产出。其 dm_reject（名义 DM-HAC lag 5 的 5% 拒绝率，与自助无关、确定性）
    # 用 cwd 的 daily_ic 在本进程逐格重算（两池 × IC/RIC，L=10/20 两行），断言对数为 840、拒绝对数相等。
    assert len(_bs) == 8 and set(_bs.L) == {10, 20}, ('analyze_bootstrap_rates.csv 行', len(_bs))
    for U_ in ('csi300', 'csi800'):
        _D = {t_: pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U_, t_)) for t_ in T7}
        for met_ in ('IC', 'RIC'):
            _np = _nr = 0
            for t_ in T7:
                S_ = {s: _D[t_][_D[t_].seed == s][met_].values for s in range(16)}
                assert all(len(v) == N_DAYS for v in S_.values())
                for a_, b_ in itertools.combinations(range(16), 2): _np += 1; _nr += dm_p(S_[a_] - S_[b_]) < .05
            g_ = _bs[(_bs.universe == U_) & (_bs.metric == met_)]
            assert len(g_) == 2 and (g_.n_pairs == _np).all() and (np.round(g_.dm_reject * _np).astype(int) == _nr).all(), \
                ('#50：analyze_bootstrap_rates.csv 与 cwd 的 daily_ic 不同窗口', U_, met_, _nr, list(g_.dm_reject * _np))
    # 2026-10-11：611 天台账 #50 的全部格子（名义拒绝率、零假设下真实水平、自助校准后拒绝率；L=10 / 20）。
    # 名义拒绝率已在上面用 cwd 的 daily_ic 逐格重算并断言相等；真实水平与校准拒绝率为结果文件值（另见下一节的独立重算）
    _E50 = {('csi300', 'IC'): ('0.073', '0.070', '0.045', '0.062', '0.057'), ('csi300', 'RIC'): ('0.081', '0.069', '0.051', '0.062', '0.069'),
            ('csi800', 'IC'): ('0.074', '0.071', '0.057', '0.063', '0.062'), ('csi800', 'RIC'): ('0.160', '0.072', '0.113', '0.063', '0.129')}
    _b10, _b20 = _bs[_bs.L == 10].set_index(['universe', 'metric']), _bs[_bs.L == 20].set_index(['universe', 'metric'])
    for (U_, met_), (dm_e, ts10, br10, ts20, br20) in _E50.items():
        chk('#50', '%s %s DM-HAC(5) 名义拒绝率（结果文件）' % (U_, met_), _b10.loc[(U_, met_), 'dm_reject'], dm_e)
        chk('#50', '%s %s DM 真实水平 L=10（结果文件）' % (U_, met_), _b10.loc[(U_, met_), 'dm_true_size'], ts10)
        chk('#50', '%s %s 自助校准后拒绝率 L=10（结果文件）' % (U_, met_), _b10.loc[(U_, met_), 'boot_reject'], br10)
        chk('#50', '%s %s DM 真实水平 L=20（结果文件）' % (U_, met_), _b20.loc[(U_, met_), 'dm_true_size'], ts20)
        chk('#50', '%s %s 自助校准后拒绝率 L=20（结果文件）' % (U_, met_), _b20.loc[(U_, met_), 'boot_reject'], br20)
def _hac_z(D, lag=5):
    D = np.atleast_2d(np.asarray(D, float)); n = D.shape[1]; E = D - D.mean(1, keepdims=True); v = (E * E).sum(1) / n
    for l in range(1, lag + 1): v = v + 2 * (1 - l / (lag + 1)) * (E[:, l:] * E[:, :-l]).sum(1) / n
    return D.mean(1) / np.sqrt(v / n)
with _sec('#50'):
    # 2026-10-11：改为每对独立抽块下标（与台账 #50 修正后的口径一致；原先 840 对共用一组下标，蒙特卡洛误差整格同向，审计清单 #61）。
    # 区间沿用原来的 ±0.02 宽度，中心换成 611 天台账值 0.113（台账：5 个随机种子 11.3–11.9%，SD 0.33 pp）
    _rng = np.random.default_rng(7); _n = N_DAYS; _L = 10; _B = 999   # 2026-10-10：619 改为输入窗口天数
    _nb = int(np.ceil(_n / _L))
    _dd = {t: pd.read_csv('backup_server/daily_ic/csi800_%s.csv' % t) for t in ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']}
    _rej = 0; _tot = 0
    import itertools as _it
    for _t, _df in _dd.items():
        _S = {s: _df[_df.seed == s].RIC.values for s in range(16)}
        assert all(len(v) == _n for v in _S.values())   # 2026-10-10：逐日序列长度必须等于窗口天数
        for _a, _b in _it.combinations(range(16), 2):
            _starts = _rng.integers(0, _n, size=(_B, _nb)); _idx = ((_starts[:, :, None] + np.arange(_L)) % _n).reshape(_B, -1)[:, :_n]
            _d = _S[_a] - _S[_b]; _z = float(_hac_z(_d)[0]); _e = _d - _d.mean(); _zb = _hac_z(_e[_idx])
            _rej += ((np.sum(np.abs(_zb) >= abs(_z)) + 1) / (_B + 1) < 0.05); _tot += 1
    assert _tot == 840
    chk_range('#50', 'csi800 RIC 自助校准后拒绝率（另一随机种子、每对独立下标重算）', _rej / _tot, 0.093, 0.133, '0.113±0.02')

# ======================================================================================================
# 2026-10-11：新增台账条目的独立重算（#27 #52 #53 #47(b) #56 #47(a) #57 #62）。
# 逐股预测从 MASTER/preds/{U}_{tag}.npz 读（619 天，含 06-17..06-30 这 8 个补齐日；dates[8] 必须是 D0），逐日 RankIC 在本文件重写：
# 当日标签非 NaN（且属于子集）的股票上，平均秩的 Pearson 相关（16 个种子一次排秩）。不读 preds/*_daily.csv，不读 r3_out/ 的任何输出。
# 用到的每个组，611 天逐种子均值须等于 cwd（w611）结果文件的 RankIC（_LINK_TOL 以内），以此证明与当前窗口同源。
_LINK_TOL = 1e-9
_TDIR = {'base': lambda U: 'results_' + U, 'graph_gat': lambda U: 'results_B' if U == 'csi300' else 'results_B800',
         'graph_gat_rand': lambda U: 'results_B' if U == 'csi300' else 'results_B800',
         'graph_gat_si': lambda U: 'results_SI' + U[3:], 'graph_gat_rand_si': lambda U: 'results_SI' + U[3:],
         'base_ind_si': lambda U: 'results_X' + U[3:]}
_PZ, _RICC = {}, {}


def _pz(U, tag):
    """预测库 npz（619 天）；同一股票池各组的 cut / inst / labels / dates 必须与 base 逐元素相同。"""
    if (U, tag) not in _PZ:
        z = np.load(os.path.join(ROOT, 'preds', '%s_%s.npz' % (U, tag)))
        r = {k: z[k] for k in ('preds', 'labels', 'cut', 'dates', 'inst')}
        assert list(z['seeds']) == list(range(16)) and r['preds'].shape[0] == 16, (U, tag, z['seeds'])
        assert len(r['dates']) == 619 and len(r['cut']) == 620 and str(r['dates'][8]) == D0 and str(r['dates'][-1]) == '2022-12-30', (U, tag)
        assert 619 - 8 == N_DAYS and r['cut'][8] == {'csi300': 2400, 'csi800': 6400}[U], (U, tag, r['cut'][8])
        if tag != 'base':
            b = _pz(U, 'base')
            assert np.array_equal(b['cut'], r['cut']) and np.array_equal(b['inst'], r['inst']) and np.array_equal(b['dates'], r['dates']) \
                and np.array_equal(b['labels'], r['labels'], equal_nan=True), ('预测库各组不对齐', U, tag)
        _PZ[U, tag] = r
    return _PZ[U, tag]


def _ric_days(P, lab, cut, mask=None):
    """P [S, N] → [S, 天]：逐日 Spearman（标签非 NaN 且 mask 为真的股票；平均秩的 Pearson）。"""
    out = np.empty((P.shape[0], len(cut) - 1))
    for k in range(len(cut) - 1):
        a, b = cut[k], cut[k + 1]; v = ~np.isnan(lab[a:b])
        if mask is not None: v &= mask[a:b]
        ry = stats.rankdata(lab[a:b][v]); ry = ry - ry.mean()
        rp = stats.rankdata(P[:, a:b][:, v], axis=1); rp = rp - rp.mean(1, keepdims=True)
        out[:, k] = rp @ ry / np.sqrt((rp * rp).sum(1) * (ry @ ry))
    return out


_IN300 = None


def _in300():
    """CSI800 预测库每一行（日，股票）是否属于当日 CSI300 截面（= CSI300 预测库的（日，股票））。"""
    global _IN300
    if _IN300 is None:
        z3, z8 = _pz('csi300', 'base'), _pz('csi800', 'base')
        assert np.array_equal(z3['dates'], z8['dates'])
        s3 = set(zip(np.repeat(np.arange(619), np.diff(z3['cut'])).tolist(), z3['inst'].tolist()))
        d8 = np.repeat(np.arange(619), np.diff(z8['cut']))
        _IN300 = np.fromiter(((d, i) in s3 for d, i in zip(d8.tolist(), z8['inst'].tolist())), bool, len(d8))
    return _IN300


def _ric(U, tag, sub=None):
    """逐种子逐日 RankIC [16, 619]；sub：None 全体、'mem' CSI800 中当日属于 CSI300 的、'non' 其余、'ens' 16 模型集成（float64 平均，[1, 619]）。"""
    if (U, tag, sub) not in _RICC:
        z = _pz(U, tag); lab = z['labels'].astype(np.float64)
        if sub == 'ens':
            r = _ric_days(z['preds'].astype(np.float64).mean(0)[None, :], lab, z['cut'])
        else:
            mask = None if sub is None else (_in300() if sub == 'mem' else ~_in300())
            assert sub is None or U == 'csi800'
            r = _ric_days(z['preds'], lab, z['cut'], mask)
        assert np.isfinite(r).all(), (U, tag, sub)
        if sub is None:   # 与 cwd 结果文件同窗口：611 天逐种子均值等于 w611 结果文件 RankIC
            rec = RK(U, _TDIR[tag](U), tag)
            assert np.abs(r[:, 8:].mean(1) - rec).max() < _LINK_TOL, ('预测库与 cwd 结果文件不同窗口', U, tag, np.abs(r[:, 8:].mean(1) - rec).max())
        _RICC[U, tag, sub] = r
    return _RICC[U, tag, sub]


_DATES = lambda: np.asarray(_pz('csi300', 'base')['dates']).astype(str)


def _acf(d, k):   # 标准样本自相关：Σ(x_t−m)(x_{t+k}−m) / Σ(x_t−m)²
    e = d - d.mean(); return float(e[k:] @ e[:-k] / (e @ e))


def _pow_n(delta, sd, n):   # 双侧 5%、单样本 t 的精确功效（非中心 t，NaN 安全的 _pow2）
    return _pow2(stats.t.ppf(.975, n - 1), n - 1, delta / (sd / math.sqrt(n)))


# ---------- #27 #52 窗口事实：测试 / 验证 pickle（原始输入，MASTER/data/opensource）
for U_, sidx_, nall_, ndec_, npad_, nrow_, nmiss_, dmean_, dmin_, dmax_, vmean_, vmin_, vmax_, vn_ in (
        ('csi300', '2400', '433', '412', '21', '183300', '305', '300.0', '300', '300', '299.1', '298', '300', '321'),
        ('csi800', '6400', '1036', '1002', '34', '488721', '1198', '799.9', '799', '800', '797.3', '795', '799', '849')):
    with _sec('#52'):
        dlt = _pk.load(open(os.path.join(ROOT, 'data/opensource/%s_dl_test.pkl' % U_), 'rb'))
        ix_ = dlt.get_index(); dt_ = pd.DatetimeIndex(ix_.get_level_values('datetime')); in_ = np.asarray(ix_.get_level_values('instrument'))
        st_ = pd.Timestamp(dlt.start); keep_ = np.asarray(dt_ >= st_)
        chk_eq('#52', '%s 测试 pickle 声明起点 dl.start' % U_, str(dlt.start)[:10], '2020-07-01')
        chk('#52', '%s 测试 pickle start_idx' % U_, dlt.start_idx, sidx_)
        chk('#52', '%s 声明起点之前的样本行（补齐日）' % U_, int((~keep_).sum()), sidx_)
        chk('#52', '%s 回看长度 step_len' % U_, dlt.step_len, '8')
        chk('#52', '%s get_index 计分天数（qlib 0.9.7 不理会 start_idx）' % U_, dt_.nunique(), '619')
        chk('#52', '%s 补齐日天数' % U_, pd.DatetimeIndex(dt_[~keep_]).nunique(), '8')
        dd_ = pd.DatetimeIndex(dt_[keep_])
        chk('#27', '%s 声明测试段天数' % U_, dd_.nunique(), '611')
        chk_eq('#27', '%s 声明测试段首日' % U_, str(dd_.min().date()), '2020-07-01'); chk_eq('#27', '%s 声明测试段末日' % U_, str(dd_.max().date()), '2022-12-30')
        chk('#27', '%s 测试 10 个完整季度（季度数）' % U_, dd_.to_period('Q').nunique(), '10')
        chk('#27', '%s 测试不同股票数（611 天）' % U_, len(set(in_[keep_])), ndec_)
        chk('#52', '%s 测试不同股票数（619 天）' % U_, len(set(in_)), nall_)
        chk('#52', '%s 只出现在补齐日上的股票数' % U_, len(set(in_[~keep_]) - set(in_[keep_])), npad_)
        arr_ = dlt.data_arr
        assert len(arr_) == len(ix_) + 1 and np.isnan(arr_[-1]).all(), (len(arr_), len(ix_))   # qlib 末尾补一行全 NaN，其余与 get_index 同序
        chk('#27', '%s 列数' % U_, arr_.shape[1], '222')
        lab_ = arr_[:-1][keep_, -1]
        chk('#27', '%s 测试样本行数（611 天）' % U_, len(lab_), nrow_); chk('#27', '%s 测试标签缺失行数（611 天）' % U_, int(np.isnan(lab_).sum()), nmiss_)
        cnt_ = pd.Series(1, index=dd_).groupby(level=0).size()
        chk('#27', '%s 测试每日股票数 均值' % U_, cnt_.mean(), dmean_); chk('#27', '%s 测试每日股票数 最少' % U_, cnt_.min(), dmin_)
        chk('#27', '%s 测试每日股票数 最多' % U_, cnt_.max(), dmax_)
        del dlt, arr_, ix_, dt_, in_, lab_
        dlv = _pk.load(open(os.path.join(ROOT, 'data/opensource/%s_dl_valid.pkl' % U_), 'rb'))
        ixv_ = dlv.get_index(); dtv_ = pd.DatetimeIndex(ixv_.get_level_values('datetime')); kv_ = np.asarray(dtv_ >= pd.Timestamp(dlv.start))
        dv_ = pd.DatetimeIndex(dtv_[kv_]); cv_ = pd.Series(1, index=dv_).groupby(level=0).size()
        chk_eq('#27', '%s 验证 pickle 声明起点 dl.start' % U_, str(dlv.start)[:10], '2020-04-01')
        chk('#27', '%s 声明验证段天数' % U_, dv_.nunique(), '59')
        chk_eq('#27', '%s 声明验证段首日 / 末日' % U_, '%s..%s' % (dv_.min().date(), dv_.max().date()), '2020-04-01..2020-06-30')
        chk('#27', '%s 验证每日股票数 均值' % U_, cv_.mean(), vmean_); chk('#27', '%s 验证每日股票数 最少' % U_, cv_.min(), vmin_)
        chk('#27', '%s 验证每日股票数 最多' % U_, cv_.max(), vmax_)
        chk('#27', '%s 验证不同股票数' % U_, len(set(np.asarray(ixv_.get_level_values('instrument'))[kv_])), vn_)
        del dlv, ixv_

# ---------- #52 补齐日上的图效应、窗口边界附近的极端日、CSI800 2020 年符号的起点敏感性（预测库，独立重算）
with _sec('#52'):
    DT_ = _DATES()
    assert DT_[8] == D0 and len(DT_) == 619
    for nm_, U_, sub_, m_e, mn_e, m611_e, sd611_e in (
            ('CSI300 股票池', 'csi300', None, '-0.02863', '-0.06648', '+0.00292', '0.026'),
            ('全 CSI800', 'csi800', None, '-0.04086', '-0.11212', '+0.00330', '0.024'),
            ('CSI800 中的 CSI300 成员', 'csi800', 'mem', '-0.04687', None, None, None),
            ('CSI800 中的非 CSI300', 'csi800', 'non', '-0.03153', None, None, None)):
        d_ = (_ric(U_, 'graph_gat_si', sub_) - _ric(U_, 'base', sub_)).mean(0)
        chk('#52', '%s 补齐日 8 天 真实图_si−MASTER 种子平均逐日差 均值' % nm_, d_[:8].mean(), m_e)
        if mn_e: chk('#52', '%s 补齐日 8 天 同上 最小' % nm_, d_[:8].min(), mn_e)
        if m611_e:
            chk('#52', '%s 611 天 同一量 均值' % nm_, d_[8:].mean(), m611_e); chk('#52', '%s 611 天 同一量 逐日 SD' % nm_, d_[8:].std(ddof=1), sd611_e)
    d8_ = (_ric('csi800', 'graph_gat_si') - _ric('csi800', 'base')).mean(0); ix_ = {x: i for i, x in enumerate(DT_)}
    for x_, e_ in (('2020-06-29', '-0.104'), ('2020-06-30', '-0.112'), ('2020-07-01', '-0.110'), ('2020-07-02', '-0.043')):
        chk('#52', '全 CSI800 %s 种子平均逐日差' % x_, d8_[ix_[x_]], e_)
    f4_ = d8_[[ix_[x] for x in ('2020-06-17', '2020-06-18', '2020-06-19', '2020-06-22')]]
    assert DT_[3] == '2020-06-22'
    chk('#52', '全 CSI800 06-17..06-22 种子平均逐日差 最小', f4_.min(), '-0.018'); chk('#52', '全 CSI800 06-17..06-22 同上 最大', f4_.max(), '+0.009')
    D8s_ = _ric('csi800', 'graph_gat_si') - _ric('csi800', 'base')
    for st_, m_e, p_e in (('2020-06-30', '-0.00169', '0.00052'), ('2020-07-01', '-0.00081', '0.056'), ('2020-07-02', '+0.00006', '0.88')):
        w_ = (DT_ >= st_) & (DT_ <= '2020-12-31'); x_ = D8s_[:, w_].mean(1)
        chk('#52', '全 CSI800 2020 年（起点 %s）真实图_si−MASTER' % st_, x_.mean(), m_e)
        chk('#52', '全 CSI800 2020 年（起点 %s）t p' % st_, stats.ttest_1samp(x_, 0).pvalue, p_e)

# ---------- #62 非 CSI300 子集（CSI800 模型只在当天不属于 CSI300 的股票上计分；611 天；预测库，独立重算）
with _sec('#62'):
    DT_ = _DATES(); W_ = np.arange(619) >= 8
    z8_ = _pz('csi800', 'base'); c8_ = z8_['cut']; non_ = ~_in300(); lab8_ = z8_['labels']
    nnon_ = np.add.reduceat(non_.astype(int), c8_[:-1]); nlab_ = np.add.reduceat((non_ & ~np.isnan(lab8_)).astype(int), c8_[:-1])
    chk('#62', '非 CSI300 每天股票数 均值（611 天）', nnon_[W_].mean(), '499.87'); chk('#62', '同上 标签非 NaN', nlab_[W_].mean(), '498.41')
    G_, B_, Rr_ = (_ric('csi800', t, 'non')[:, W_] for t in ('graph_gat_si', 'base', 'graph_gat_rand_si'))
    g_, b_, r_ = G_.mean(1), B_.mean(1), Rr_.mean(1)
    chk('#62', '非 CSI300 MASTER RankIC', b_.mean(), '0.05134'); chk('#62', '非 CSI300 真实图_si RankIC', g_.mean(), '0.05483')
    d_ = g_ - b_
    chk('#62', '非 CSI300 真实图_si−MASTER 均值', d_.mean(), '+0.00348'); chk('#62', '同上 SD', d_.std(ddof=1), '0.00089')
    chk('#62', '同上 为正个数', (d_ > 0).sum(), '16'); chk('#62', '同上 t p', stats.ttest_1samp(d_, 0).pvalue, '9.8e-11')
    chk('#62', '同上 Wilcoxon p', stats.wilcoxon(d_).pvalue, '3.1e-5')
    d_ = r_ - b_
    chk('#62', '非 CSI300 随机图_si−MASTER 均值', d_.mean(), '-0.00017'); chk('#62', '同上 为正个数', (d_ > 0).sum(), '8')
    chk('#62', '同上 t p', stats.ttest_1samp(d_, 0).pvalue, '0.16')
    d_ = g_ - r_
    chk('#62', '非 CSI300 真实图_si−随机图_si 均值', d_.mean(), '+0.00366'); chk('#62', '同上 为正个数', (d_ > 0).sum(), '16')
    chk('#62', '同上 t p', stats.ttest_1samp(d_, 0).pvalue, '4.2e-10')
    dm_ = (_ric('csi800', 'graph_gat_si', 'mem') - _ric('csi800', 'base', 'mem'))[:, W_]
    chk('#62', 'CSI800 中的 CSI300 成员 真实图_si−MASTER 均值', dm_.mean(1).mean(), '+0.00345')
    chk('#62', '同上 为正个数', (dm_.mean(1) > 0).sum(), '16'); chk('#62', '同上 t p', stats.ttest_1samp(dm_.mean(1), 0).pvalue, '3.5e-8')
    dn_ = (G_ - B_).mean(0); dmm_ = dm_.mean(0); du_ = (_ric('csi300', 'graph_gat_si') - _ric('csi300', 'base'))[:, W_].mean(0)
    chk('#62', '逐日差相关 非 CSI300 vs CSI300 成员', np.corrcoef(dn_, dmm_)[0, 1], '0.754')
    chk('#62', '逐日差相关 非 CSI300 vs CSI300 股票池', np.corrcoef(dn_, du_)[0, 1], '0.523')
    chk('#62', '逐日差相关 CSI300 成员 vs CSI300 股票池', np.corrcoef(dmm_, du_)[0, 1], '0.620')
    yr_ = np.array([x[:4] for x in DT_[W_]])
    for y_, m_e, n_e, p_e in (('2020', '-0.00026', '6', '0.56'), ('2021', '+0.00352', '16', None), ('2022', '+0.00539', '16', None)):
        x_ = (G_ - B_)[:, yr_ == y_].mean(1)
        chk('#62', '非 CSI300 %s 年 真实图_si−MASTER' % y_, x_.mean(), m_e); chk('#62', '非 CSI300 %s 年 为正个数' % y_, (x_ > 0).sum(), n_e)
        if p_e: chk('#62', '非 CSI300 %s 年 t p' % y_, stats.ttest_1samp(x_, 0).pvalue, p_e)
    x_ = dm_[:, yr_ == '2020'].mean(1)
    chk('#62', 'CSI300 成员 2020 年 真实图_si−MASTER', x_.mean(), '+0.00153'); chk('#62', '同上 为正个数', (x_ > 0).sum(), '11')
    chk('#62', '同上 t p', stats.ttest_1samp(x_, 0).pvalue, '0.035')

# ---------- #53 #47(b) 时间序列推断（611 天；对齐 graph_gat_si − base、匹配 graph_gat − graph_gat_rand；预测库，独立重算）
# 季度：每季的种子平均差值（等权 t，df=9；按天数加权 WLS 与按季度聚类 CR1）；逐日：种子平均逐日差值的 Newey-West（Bartlett，1/T）
# 正态参照 p（即本文件的 dm_p）；16 模型集成（float64 平均）的逐日 DM-HAC p；标准样本自相关；年度；两池嵌套；季度 t 检验的功效。
# 不重算固定 b 模拟与块自助（蒙特卡洛，B=1e6，开销大），见 r3_time.py。
_E53 = {('csi300', 'aligned'): dict(q=('+0.00297', '0.00691', '6', '0.21'), wls='0.21', cr1='0.21', hac=('0.0060', '0.089', '0.10', '0.12', '0.14'),
                                    ens=('+0.00384', '0.051', '0.061', '0.078', '0.094'), acf=('0.66', '0.35', '0.10', '-0.06', '-0.05')),
        ('csi800', 'aligned'): dict(q=('+0.00335', '0.00511', '8', '0.068'), wls='0.075', cr1='0.078', hac=('0.00071', '0.035', '0.039', '0.042', '0.042'),
                                    ens=('+0.00389', '0.033', '0.036', '0.039', '0.039'), acf=('0.63', '0.35', '0.13', '-0.09', '-0.07')),
        ('csi300', 'matched'): dict(q=('+0.00299', '0.00665', '7', '0.19'), hac=(None, '0.083', '0.10', '0.12', '0.13'),
                                    ens=(None, '0.056', '0.071', '0.088', '0.11'), acf=('0.67', '0.37', '0.12', '-0.05', '-0.04'),
                                    yr={'2020': ('+0.00223', '14', '0.00016'), '2021': ('-0.00170', '4', '0.0074'), '2022': ('+0.00793', '16', None)}),
        ('csi800', 'matched'): dict(q=('+0.00312', '0.00477', '8', '0.069'), hac=(None, '0.037', '0.040', '0.040', '0.037'),
                                    ens=(None, '0.045', '0.050', '0.051', '0.052'), acf=('0.63', '0.35', '0.13', '-0.09', '-0.08'),
                                    yr={'2020': ('-0.00059', '7', '0.088'), '2021': ('+0.00317', '14', None), '2022': ('+0.00491', '16', None)})}
_CON53 = {'aligned': ('graph_gat_si', 'base'), 'matched': ('graph_gat', 'graph_gat_rand')}
_D53 = {}
with _sec('#53'):
    DT_ = _DATES(); W_ = np.arange(619) >= 8
    dts_ = pd.DatetimeIndex(pd.to_datetime(DT_[W_])); q_ = dts_.to_period('Q'); qs_ = sorted(set(q_))
    assert len(qs_) == 10 and str(qs_[0]) == '2020Q3' and str(qs_[-1]) == '2022Q4', qs_
    nq_ = np.array([(q_ == k).sum() for k in qs_])
    for (U_, c_), e_ in _E53.items():
        ga_, gb_ = _CON53[c_]
        Dm_ = (_ric(U_, ga_) - _ric(U_, gb_))[:, W_]; d_ = Dm_.mean(0); _D53[U_, c_] = pd.Series(d_, index=dts_)
        lab_ = '%s %s' % (U_, '对齐' if c_ == 'aligned' else '匹配')
        xq_ = np.array([Dm_[:, np.asarray(q_ == k)].mean(1).mean() for k in qs_])
        chk('#53', '%s 10 季度 均值' % lab_, xq_.mean(), e_['q'][0]); chk('#53', '%s 10 季度 SD' % lab_, xq_.std(ddof=1), e_['q'][1])
        chk('#53', '%s 10 季度 为正个数' % lab_, (xq_ > 0).sum(), e_['q'][2]); chk('#53', '%s 10 季度 t p' % lab_, stats.ttest_1samp(xq_, 0).pvalue, e_['q'][3])
        if 'wls' in e_:
            w_ = nq_ / nq_.sum(); m_ = (w_ * xq_).sum()
            se_w = math.sqrt((w_ * (xq_ - m_) ** 2).sum() / 9); se_c = math.sqrt(((w_ * (xq_ - m_)) ** 2).sum() * 10 / 9)
            chk('#53', '%s 10 季度 WLS（按天加权）p' % lab_, 2 * stats.t.sf(abs(m_ / se_w), 9), e_['wls'])
            chk('#53', '%s 10 季度 CR1 p' % lab_, 2 * stats.t.sf(abs(m_ / se_c), 9), e_['cr1'])
        if (U_, c_) == ('csi300', 'aligned'):
            chk('#53', '%s 季度值 最小（2021Q1）' % lab_, xq_.min(), '-0.00518'); chk('#53', '%s 季度值 最大（2022Q2）' % lab_, xq_.max(), '+0.01334')
            assert str(qs_[int(xq_.argmin())]) == '2021Q1' and str(qs_[int(xq_.argmax())]) == '2022Q2'
        for L_, pe_ in zip((0, 5, 10, 20, 60), e_['hac']):
            if pe_ is not None: chk('#53', '%s 种子平均逐日差 HAC p（lag %d）' % (lab_, L_), dm_p(d_, L_), pe_)
        E_ = (_ric(U_, ga_, 'ens') - _ric(U_, gb_, 'ens'))[0, W_]
        if e_['ens'][0] is not None: chk('#53', '%s 16 模型集成 逐日差 均值' % lab_, E_.mean(), e_['ens'][0])
        for L_, pe_ in zip((5, 10, 20, 60), e_['ens'][1:]):
            chk('#53', '%s 16 模型集成 逐日 DM-HAC p（lag %d）' % (lab_, L_), dm_p(E_, L_), pe_)
        for k_, ae_ in enumerate(e_['acf'], 1):
            chk('#53', '%s 种子平均逐日差 ACF lag %d' % (lab_, k_), _acf(d_, k_), ae_)
        for y_, ye_ in e_.get('yr', {}).items():
            x_ = Dm_[:, np.asarray(dts_.year == int(y_))].mean(1)
            chk('#53', '%s %s 年 逐种子差 均值' % (lab_, y_), x_.mean(), ye_[0]); chk('#53', '%s %s 年 为正个数' % (lab_, y_), (x_ > 0).sum(), ye_[1])
            if ye_[2]: chk('#53', '%s %s 年 t p' % (lab_, y_), stats.ttest_1samp(x_, 0).pvalue, ye_[2])
        if c_ == 'aligned':   # #47(b)：季度 t 检验（n=10，观测季度 SD）的功效
            sdq_ = xq_.std(ddof=1); obs_ = Dm_.mean(1).mean()
            pe47 = {'csi300': ('0.176', '0.00688', '2.75', '62', '0.223', '2.36', '47'), 'csi800': ('0.283', '0.00509', '2.03', '35', '0.447', '1.54', '21')}[U_]
            from scipy import optimize as _opt
            d80_ = _opt.brentq(lambda x: _pow_n(x, sdq_, 10) - .8, 1e-6, 0.2, xtol=1e-12)
            n_ref = next(n for n in range(3, 5000) if _pow_n(0.0025, sdq_, n) >= .8)
            n_obs = next(n for n in range(3, 5000) if _pow_n(obs_, sdq_, n) >= .8)
            chk('#47', '%s 季度检验 检出 +0.0025 的功效' % U_, _pow_n(0.0025, sdq_, 10), pe47[0])
            chk('#47', '%s 季度检验 80%% 功效所需效应' % U_, d80_, pe47[1]); chk('#47', '%s 同上 为 +0.0025 的倍数' % U_, d80_ / 0.0025, pe47[2])
            chk('#47', '%s 季度检验 +0.0025 需季度数' % U_, n_ref, pe47[3])
            chk('#47', '%s 季度检验 检出实测效应的功效' % U_, _pow_n(obs_, sdq_, 10), pe47[4])
            chk('#47', '%s 同上 80%% 功效所需效应为实测效应的倍数' % U_, d80_ / obs_, pe47[5]); chk('#47', '%s 实测效应需季度数' % U_, n_obs, pe47[6])
    # 两池嵌套：每天 CSI300 占 CSI800 截面的比例；两池种子平均逐日差值（及季度均值）的相关
    z3_, z8_ = _pz('csi300', 'base'), _pz('csi800', 'base'); sh_, out_ = [], 0
    for k_ in np.flatnonzero(W_):
        s3_ = set(z3_['inst'][z3_['cut'][k_]:z3_['cut'][k_ + 1]]); s8_ = set(z8_['inst'][z8_['cut'][k_]:z8_['cut'][k_ + 1]])
        sh_.append(len(s3_ & s8_) / len(s8_)); out_ = max(out_, len(s3_ - s8_))
    chk('#53', '两池嵌套：CSI300 占 CSI800 截面比例 均值', np.mean(sh_), '0.3751'); chk('#53', '两池嵌套：CSI300 不在 CSI800 中的股票 每天最多', out_, '0')
    for c_, r_e, rq_e in (('aligned', '0.59', '0.67'), ('matched', '0.54', '0.57')):
        a_, b_ = _D53['csi300', c_], _D53['csi800', c_]
        chk('#53', '%s 两池种子平均逐日差 相关' % c_, np.corrcoef(a_, b_)[0, 1], r_e)
        qa_, qb_ = a_.groupby(a_.index.to_period('Q')).mean(), b_.groupby(b_.index.to_period('Q')).mean()
        chk('#53', '%s 两池季度均值 相关' % c_, np.corrcoef(qa_, qb_)[0, 1], rq_e)

# ---------- #57 行业指示分支 − MASTER：2021-07-30 申万切换前后、年度、季度、逐日 HAC（611 天；预测库，独立重算）
with _sec('#57'):
    DT_ = _DATES(); W_ = np.arange(619) >= 8; d6_ = DT_[W_]; SW_ = '2021-07-30'
    pre_, post_ = d6_ < SW_, d6_ >= SW_
    assert pre_.sum() == 265 and post_.sum() == 346, (pre_.sum(), post_.sum())
    q_ = pd.DatetimeIndex(pd.to_datetime(d6_)).to_period('Q'); qs_ = sorted(set(q_)); assert len(qs_) == 10
    for U_, e_ in (('csi300', dict(full=('-0.00160', '0', '1.1e-11'), pre=('-0.00266', '0', '1.4e-9'), post=('-0.00079', '1', '1.1e-6'),
                                    yr=('-0.00410', '-0.00083', '-0.00108'), hac=(('0.024', '0.021'), ('0.0020', '0.0013'), ('0.45', None)),
                                    corr='0.746', sig=('7', '8'), qt=('-0.00156', '0.00262', '0.093'), qsame='6', qmin='-0.00507', qmax='+0.00289')),
                   ('csi800', dict(full=('-0.00076', '0', '4.1e-7'), pre=('-0.00172', '0', '3.2e-9'), post=('-0.00003', '9', '0.76'),
                                    yr=('-0.00237', '-0.00033', '-0.00035'), hac=(('0.33', '0.31'), ('0.059', '0.041'), ('0.98', None)),
                                    corr='0.886', sig=('0', '0'), qt=('-0.00075', '0.00230', '0.33'), qsame='6', qmin=None, qmax=None))):
        dd_ = (_ric(U_, 'base_ind_si') - _ric(U_, 'base'))[:, W_]; x_ = dd_.mean(0)
        for nm_, m_, (me_, ne_, pe_), (h5_, h20_) in (('全期', np.ones(len(d6_), bool), e_['full'], e_['hac'][0]),
                                                     ('切换前（2020-07-01..2021-07-29）', pre_, e_['pre'], e_['hac'][1]),
                                                     ('切换后（2021-07-30..2022-12-30）', post_, e_['post'], e_['hac'][2])):
            a_ = dd_[:, m_].mean(1)
            chk('#57', '%s %s 行业指示_si−MASTER' % (U_, nm_), a_.mean(), me_); chk('#57', '%s %s 为正个数' % (U_, nm_), (a_ > 0).sum(), ne_)
            chk('#57', '%s %s t p' % (U_, nm_), stats.ttest_1samp(a_, 0).pvalue, pe_)
            chk('#57', '%s %s 种子平均逐日差 HAC p（lag 5）' % (U_, nm_), dm_p(x_[m_], 5), h5_)
            if h20_: chk('#57', '%s %s 种子平均逐日差 HAC p（lag 20）' % (U_, nm_), dm_p(x_[m_], 20), h20_)
        for y_, ye_ in zip(('2020', '2021', '2022'), e_['yr']):
            chk('#57', '%s %s 年 行业指示_si−MASTER' % (U_, y_), dd_[:, np.array([s[:4] == y_ for s in d6_])].mean(1).mean(), ye_)
        c_ = np.corrcoef(dd_); chk('#57', '%s 16 个种子逐日差 两两相关 均值' % U_, c_[~np.eye(16, dtype=bool)].mean(), e_['corr'])
        chk('#57', '%s 单种子逐日 HAC lag 5 显著个数' % U_, sum(dm_p(dd_[s], 5) < .05 for s in range(16)), e_['sig'][0])
        chk('#57', '%s 单种子逐日 HAC lag 20 显著个数' % U_, sum(dm_p(dd_[s], 20) < .05 for s in range(16)), e_['sig'][1])
        qm_ = np.array([x_[np.asarray(q_ == k)].mean() for k in qs_])
        chk('#57', '%s 10 季度 均值' % U_, qm_.mean(), e_['qt'][0]); chk('#57', '%s 10 季度 SD' % U_, qm_.std(ddof=1), e_['qt'][1])
        chk('#57', '%s 10 季度 t p' % U_, stats.ttest_1samp(qm_, 0).pvalue, e_['qt'][2])
        qs_seed = np.array([dd_[:, np.asarray(q_ == k)].mean(1) for k in qs_])   # [10, 16]
        chk('#57', '%s 全体种子同号的季度数' % U_, int(((qs_seed > 0).all(1) | (qs_seed < 0).all(1)).sum()), e_['qsame'])
        if e_['qmin']:
            chk('#57', '%s 季度值 最小' % U_, qm_.min(), e_['qmin']); chk('#57', '%s 季度值 最大' % U_, qm_.max(), e_['qmax'])

# ---------- #56 #47(a) 对齐对照的置信区间与等效界（611 天；cwd 结果文件，按种子配对）
with _sec('#56'):
    def _ci(d, lv): return stats.t.interval(lv, len(d) - 1, d.mean(), d.std(ddof=1) / math.sqrt(len(d)))
    def _tost(d, b):
        se = d.std(ddof=1) / math.sqrt(len(d)); return max(stats.t.sf((d.mean() + b) / se, len(d) - 1), stats.t.cdf((d.mean() - b) / se, len(d) - 1))
    _A56 = {}
    for U_ in ('csi300', 'csi800'):
        s_ = U_[3:]
        A_ = {'base': _rk(U_, 'results_' + U_, 'base'), 'graph_gat': _rk(U_, 'results_B' if U_ == 'csi300' else 'results_B800', 'graph_gat'),
              'graph_gat_rand': _rk(U_, 'results_B' if U_ == 'csi300' else 'results_B800', 'graph_gat_rand'),
              'graph_gat_si': _rk(U_, 'results_SI' + s_, 'graph_gat_si'), 'graph_gat_rand_si': _rk(U_, 'results_SI' + s_, 'graph_gat_rand_si'),
              'base_ffn': _rk(U_, 'results_E' + s_, 'base_ffn'), 'base_ffn_si': _rk(U_, 'results_E' + s_, 'base_ffn_si'),
              'graph_gat_fixed_si': _rk(U_, 'results_X' + s_, 'graph_gat_fixed_si'), 'base_ind_si': _rk(U_, 'results_X' + s_, 'base_ind_si'),
              'base_dm': _rk(U_, 'results_D' + s_, 'base_dm')}
        _A56[U_] = A_; ge_ = (A_['graph_gat_si'] - A_['base']).mean()
        # (a, b, 名称, 均值, 为正, t p, W p, 95%CI, 90%CI, 最小等效界, 占图效应 %, TOST(±0.0005) p)；None = 台账未给
        rows_ = {'csi300': (('graph_gat_rand_si', 'base', '打乱图_si−MASTER', '-0.00022', '6', '0.17', '0.23', ('-0.00055', '+0.00011'), ('-0.00049', '+0.00005'), '0.00049', '17', '0.047'),
                            ('base_ffn_si', 'base', '容量_si−MASTER', '+0.00017', '13', '0.30', '0.039', ('-0.00017', '+0.00051'), None, '0.00045', '15', '0.028'),
                            ('graph_gat_fixed_si', 'base', '固定分组_si−MASTER', '+0.00009', '8', '0.58', '0.60', ('-0.00025', '+0.00042'), None, '0.00036', '12', '0.0093'),
                            ('graph_gat_fixed_si', 'graph_gat_rand_si', '固定分组_si−打乱图_si', '+0.00031', '12', '0.0087', '0.011', ('+0.00009', '+0.00053'), None, None, None, None),
                            ('base_ind_si', 'base', '行业指示_si−MASTER', '-0.00160', None, None, None, ('-0.00179', '-0.00142'), None, None, None, None),
                            ('base_dm', 'base', '去均值−MASTER', '-0.02850', None, None, None, ('-0.03109', '-0.02590'), None, None, None, None),
                            ('base_ffn', 'base', '容量−MASTER（不对齐）', '+0.00086', None, None, None, ('-0.00254', '+0.00425'), None, '0.00365', '125', None),
                            ('graph_gat_si', 'graph_gat', '图 对齐−不对齐', '-0.00010', None, '0.96', None, ('-0.00389', '+0.00369'), None, None, None, None),
                            ('graph_gat_rand_si', 'graph_gat_rand', '打乱图 对齐−不对齐', '-0.00032', None, None, None, None, None, None, None, None),
                            ('base_ffn_si', 'base_ffn', '容量 对齐−不对齐', '-0.00069', None, None, None, None, None, None, None, None)),
                 'csi800': (('graph_gat_rand_si', 'base', '打乱图_si−MASTER', '-0.00009', '8', '0.48', '0.90', ('-0.00034', '+0.00017'), ('-0.00029', '+0.00012'), '0.00029', '9', '0.0016'),
                            ('base_ffn_si', 'base', '容量_si−MASTER', '-0.00018', '9', '0.27', '0.56', ('-0.00051', '+0.00015'), None, '0.00045', '14', '0.028'),
                            ('graph_gat_fixed_si', 'base', '固定分组_si−MASTER', '-0.00017', '6', '0.21', '0.27', ('-0.00045', '+0.00011'), None, '0.00040', '12', '0.012'),
                            ('graph_gat_fixed_si', 'graph_gat_rand_si', '固定分组_si−打乱图_si', '-0.00008', '5', '0.29', None, None, None, '0.00022', '7', '3.9e-5'),
                            ('base_ind_si', 'base', '行业指示_si−MASTER', '-0.00076', None, None, None, ('-0.00095', '-0.00057'), None, None, None, None),
                            ('base_dm', 'base', '去均值−MASTER', '-0.01275', None, None, None, ('-0.01499', '-0.01051'), None, None, None, None),
                            ('base_ffn', 'base', '容量−MASTER（不对齐）', '-0.00042', None, None, None, ('-0.00328', '+0.00244'), None, '0.00277', '84', None),
                            ('graph_gat_si', 'graph_gat', '图 对齐−不对齐', '+0.00083', None, '0.58', None, ('-0.00227', '+0.00393'), None, None, None, None),
                            ('graph_gat_rand_si', 'graph_gat_rand', '打乱图 对齐−不对齐', '+0.00053', None, None, None, None, None, None, None, None),
                            ('base_ffn_si', 'base_ffn', '容量 对齐−不对齐', '+0.00024', None, None, None, None, None, None, None, None))}[U_]
        for a_, b_, nm_, me_, ne_, pt_, pw_, c95_, c90_, bd_, pct_, tp_ in rows_:
            d_ = A_[a_] - A_[b_]; lb_ = '%s %s' % (U_, nm_)
            chk('#56', lb_ + ' 均值', d_.mean(), me_)
            if ne_: chk('#56', lb_ + ' 为正个数', (d_ > 0).sum(), ne_)
            if pt_: chk('#56', lb_ + ' t p', stats.ttest_1samp(d_, 0).pvalue, pt_)
            if pw_: chk('#56', lb_ + ' Wilcoxon p', stats.wilcoxon(d_).pvalue, pw_)
            if c95_:
                c_ = _ci(d_, .95); chk('#56', lb_ + ' 95%CI 下', c_[0], c95_[0]); chk('#56', lb_ + ' 95%CI 上', c_[1], c95_[1])
            c9_ = _ci(d_, .90)
            if c90_: chk('#56', lb_ + ' 90%CI 下', c9_[0], c90_[0]); chk('#56', lb_ + ' 90%CI 上', c9_[1], c90_[1])
            if bd_:
                bnd_ = max(abs(c9_[0]), abs(c9_[1]))
                chk('#56', lb_ + ' 最小等效界（90%CI 两端绝对值较大者）', bnd_, bd_); chk('#56', lb_ + ' 最小等效界占图效应 %', 100 * bnd_ / ge_, pct_)
            if tp_: chk('#56', lb_ + ' TOST(±0.0005) p', _tost(d_, 0.0005), tp_)
        # 台账：对齐 − 不对齐（图、打乱图、容量三组）均 p ≥ 0.58（两位有效数字，故下限取 0.575）
        chk_range('#56', '%s 对齐−不对齐 三组 t p 最小（台账：均 ≥0.58）' % U_, min(stats.ttest_1samp(A_[a] - A_[b], 0).pvalue
                  for a, b in (('graph_gat_si', 'graph_gat'), ('graph_gat_rand_si', 'graph_gat_rand'), ('base_ffn_si', 'base_ffn'))), 0.575, 1.0, '≥0.58')
        # #47(a)：容量_si − MASTER 逐种子
        d_ = A_['base_ffn_si'] - A_['base']; k_ = int(d_.argmin())
        chk('#47', '%s 容量_si−MASTER 中位数' % U_, np.median(d_), '+0.00017' if U_ == 'csi300' else '+0.00004')
        chk('#47', '%s 容量_si−MASTER 最小' % U_, d_[k_], '-0.00181' if U_ == 'csi300' else '-0.00137')
        chk('#47', '%s 容量_si−MASTER 最小的种子号' % U_, k_, '10' if U_ == 'csi300' else '8')
        if U_ == 'csi300':
            chk('#47', 'csi300 容量_si−MASTER 符号检验 p', stats.binomtest(int((d_ > 0).sum()), int((d_ != 0).sum())).pvalue, '0.021')
            chk('#47', 'csi300 容量_si−MASTER 去掉最小种子后 t p', stats.ttest_1samp(np.delete(d_, k_), 0).pvalue, '0.0070')
    # 打乱图、容量、固定分组（对 MASTER）：两池 90% CI 全在 ±0.0005 内；95% CI 端点至多为图效应的 19%
    _b90, _p95 = [], []
    for U_, A_ in _A56.items():
        ge_ = (A_['graph_gat_si'] - A_['base']).mean()
        for a_ in ('graph_gat_rand_si', 'base_ffn_si', 'graph_gat_fixed_si'):
            d_ = A_[a_] - A_['base']; _b90.append(max(abs(x) for x in _ci(d_, .90))); _p95.append(100 * max(abs(x) for x in _ci(d_, .95)) / ge_)
    chk_range('#56', '三个对照两池 90%CI 端点绝对值 最大（台账：全在 ±0.0005 内）', max(_b90), 0, 0.0005, '<0.0005')
    chk('#56', '三个对照两池 95%CI 端点 至多占图效应 %', max(_p95), '19')

# ======================================================================================================
# 2026-10-12（第五轮，SPEC5 3.7）：新增台账条目 #73 #74 #75 #76 的独立重算。不调用 r3_design_seeds.py / r3_industry_stockday.py /
# r3_crossmachine.py / paper_figs.py，不读 r3_out/ 的任何输出，也不读 analyze_SI_*.csv 与 preds/*_daily.csv：
# 正式实验的逐种子 RankIC 读 cwd（w611）结果文件（RK）；逐股预测读 MASTER/preds/{U}_{tag}.npz，逐日 RankIC 用本文件的 _ric_days；
# 设计阶段读 MASTER/experiments.csv；行业记录读 MASTER/industry_raw.csv（不导入 industry_graph.py，代码规范化与生效记录查找在此重写）。
# （#61 的最大回撤见 #42 节：回测函数另返回含初始净值 1 的最大回撤，表 5 十格逐格核对。）

# ---------- #73 设计阶段种子与正式实验的重叠（设计阶段：旧协议 619 天；正式：611 天）
with _sec('#73'):
    E73_ = pd.read_csv(os.path.join(ROOT, 'experiments.csv'))
    E73_ = E73_[(E73_.universe == 'csi300') & (E73_.n_epoch == 40) & E73_.tag.isin(['base', 'graph_gat'])]
    assert not E73_.duplicated(['tag', 'seed']).any(), '#73：设计阶段同一 tag、seed 有重复行'
    P73_ = E73_.pivot(index='seed', columns='tag', values='RankIC')
    assert list(P73_.index) == list(range(16)) and P73_.notna().all().all(), P73_
    old73_ = (P73_['graph_gat'] - P73_['base']).to_numpy(float)
    chk('#73', '设计阶段（旧协议，619 天）seeds 0–4 graph_gat−base 均值', old73_[:5].mean(), '+0.00522')
    chk('#73', '设计阶段 seeds 0–4 为正个数', (old73_[:5] > 0).sum(), '3')
    chk('#73', '设计阶段 seeds 0–4 t p（手算）', _t2(old73_[:5]), '0.158')
    chk('#73', '设计阶段 seeds 0–15 均值（同 #6）', old73_.mean(), '+0.00233')
    chk('#73', '设计阶段 seeds 0–15 为正个数', (old73_ > 0).sum(), '8')
    chk('#73', '设计阶段 seeds 0–15 t p（手算，同 #6）', _t2(old73_), '0.147')
    F73_ = {}
    for U_ in ('csi300', 'csi800'):
        rb_ = 'results_B' if U_ == 'csi300' else 'results_B800'
        F73_[U_] = {'base': RK(U_, 'results_' + U_, 'base'), 'real': RK(U_, rb_, 'graph_gat'), 'rand': RK(U_, rb_, 'graph_gat_rand'),
                    'real_si': RK(U_, 'results_SI' + U_[3:], 'graph_gat_si')}

    def _pr73(x, y):   # Pearson r 与双侧 p（t 分布，n−2 自由度，手算）
        r = float(np.corrcoef(x, y)[0, 1]); t = r * math.sqrt((len(x) - 2) / (1 - r * r))
        return r, 2 * stats.t.sf(abs(t), len(x) - 2)
    f73_ = F73_['csi300']
    for nm_, a_, b_, er_, ep_, es_ in (('普通 real−base', 'real', 'base', '0.701', '0.0025', '0.644'),
                                       ('对齐 real_si−base', 'real_si', 'base', '0.187', '0.49', '0.141'),
                                       ('匹配 real−rand', 'real', 'rand', '0.038', '0.89', '0.106')):
        g_ = f73_[a_] - f73_[b_]; r_, p_ = _pr73(old73_, g_)
        chk('#73', 'CSI300 设计阶段增益与正式%s增益 Pearson' % nm_, r_, er_)
        chk('#73', 'CSI300 设计阶段增益与正式%s增益 Pearson p' % nm_, p_, ep_)
        chk('#73', 'CSI300 设计阶段增益与正式%s增益 Spearman' % nm_, np.corrcoef(stats.rankdata(old73_), stats.rankdata(g_))[0, 1], es_)
    for nm_, a_, b_, e_ in (('base 对 base', 'base', 'base', '0.726'), ('graph_gat 对 real（普通图模型）', 'graph_gat', 'real', '0.684'),
                            ('graph_gat 对 real_si（对齐图模型）', 'graph_gat', 'real_si', '-0.027')):
        chk('#73', 'CSI300 同一臂逐种子 RankIC 相关 %s' % nm_, _pr73(P73_[a_].to_numpy(float), f73_[b_])[0], e_)
    # 按种子分组：lo = seeds 0–4（设计阶段用过），hi = seeds 5–15。元组：0–4 均值、0–4 为正个数、5–15 均值、5–15 SD、5–15 为正个数、
    # 5–15 t p、5–15 Wilcoxon p（None 不核）
    G73_ = {('csi300', '普通'): ('real', 'base', '+0.00426', '4', '+0.00245', '0.00762', '9', '0.31', None),
            ('csi300', '对齐'): ('real_si', 'base', '+0.00255', '5', '+0.00308', '0.00074', '11', '7.8e-8', '0.00098'),
            ('csi300', '匹配'): ('real', 'rand', '+0.00272', '5', '+0.00301', None, '11', '0.0003', None),
            ('csi800', '普通'): ('real', 'base', '+0.00142', '2', '+0.00294', None, '8', '0.11', None),
            ('csi800', '对齐'): ('real_si', 'base', '+0.00286', '5', '+0.00350', '0.00104', '11', '5.9e-7', '0.00098'),
            ('csi800', '匹配'): ('real', 'rand', '+0.00264', '5', '+0.00329', None, '11', '1e-5', None)}
    W73_ = []
    for (U_, nm_), (a_, b_, m0_, n0_, m1_, sd1_, n1_, p1_, w1_) in G73_.items():
        g_ = F73_[U_][a_] - F73_[U_][b_]; lo_, hi_ = g_[:5], g_[5:]
        lb_ = '%s %s %s−%s' % (U_, nm_, a_, b_)
        chk('#73', lb_ + ' seeds 0–4 均值', lo_.mean(), m0_); chk('#73', lb_ + ' seeds 0–4 为正个数', (lo_ > 0).sum(), n0_)
        chk('#73', lb_ + ' seeds 5–15 均值', hi_.mean(), m1_); chk('#73', lb_ + ' seeds 5–15 为正个数', (hi_ > 0).sum(), n1_)
        if sd1_: chk('#73', lb_ + ' seeds 5–15 SD', hi_.std(ddof=1), sd1_)
        chk('#73', lb_ + ' seeds 5–15 t p（手算）', _t2(hi_), p1_)
        if w1_: chk('#73', lb_ + ' seeds 5–15 Wilcoxon p', stats.wilcoxon(hi_).pvalue, w1_)
        W73_.append(stats.ttest_ind(lo_, hi_, equal_var=False).pvalue)
    chk('#73', '六组 seeds 0–4 与 5–15 两组均值差 Welch p 最小', min(W73_), '0.12')
    chk('#73', '六组 seeds 0–4 与 5–15 两组均值差 Welch p 最大', max(W73_), '0.70')

# ---------- #74 申万行业历史的时间字段与股票日覆盖（记录层面与 611 天股票日层面）
with _sec('#74'):
    import hashlib as _hl74, datetime as _dt74
    p74_ = os.path.join(ROOT, 'industry_raw.csv'); b74_ = open(p74_, 'rb').read()
    chk_eq('#74', 'industry_raw.csv sha256', _hl74.sha256(b74_).hexdigest(), '5a490c00ad930bdb61b24a531b6ea58b81c0538a2cfbac892671c662d8d23386')
    chk_eq('#74', 'w611/industry_raw.csv 与 MASTER/industry_raw.csv 逐字节相同', open(os.path.join(ROOT, 'w611', 'industry_raw.csv'), 'rb').read() == b74_, True)
    OUT.append(('#74', 'industry_raw.csv 修改时间（拷贝后会变，只作信息）', '2026-08-29 10:46:58',
                _dt74.datetime.fromtimestamp(os.stat(p74_).st_mtime).strftime('%Y-%m-%d %H:%M:%S'), '信息'))
    q74_ = pd.read_csv(p74_, dtype=str, encoding='utf-8-sig')
    assert [c.strip() for c in q74_.columns] == ['股票代码', '计入日期', '行业代码', '更新日期'], list(q74_.columns)
    q74_.columns = ['c', 'i', 'k', 'u']
    R74_ = pd.DataFrame({'sym': q74_.c.str.extract(r'(\d{6})', expand=False), 'inc': pd.to_datetime(q74_.i), 'upd': pd.to_datetime(q74_.u),
                         'code': q74_.k.str.strip()})
    assert R74_.notna().all().all() and not R74_.duplicated(['sym', 'inc']).any()
    R74_ = R74_.sort_values(['sym', 'inc'], kind='stable').reset_index(drop=True)
    chk('#74', '记录数', len(R74_), '12905'); chk('#74', '股票数', R74_.sym.nunique(), '5914')
    DB74_ = R74_.upd.min()
    chk_eq('#74', '最早的更新戳（数据库首次载入）', str(DB74_), '2015-10-26 10:31:00')
    chk_eq('#74', '最晚的更新戳（抓取前一天）', str(R74_.upd.max()), '2026-08-28 12:56:00')
    B14_, B21_ = pd.Timestamp('2014-02-21'), pd.Timestamp('2021-07-30')
    s14_ = R74_[R74_.inc == B14_]
    chk('#74', '2014-02-21 批次记录数', len(s14_), '1123')
    chk('#74', '2014-02-21 批次中更新年份为 2024 的条数', (s14_.upd.dt.year == 2024).sum(), '1123')
    for d_, n_ in (('2024-09-27', '1058'), ('2024-10-08', '43'), ('2024-10-09', '21'), ('2024-09-30', '1')):
        chk('#74', '2014-02-21 批次 更新于 %s 的条数' % d_, (s14_.upd.dt.normalize() == pd.Timestamp(d_)).sum(), n_)
    odd_ = R74_[(R74_.inc.dt.normalize() == B14_) & (R74_.inc != B14_)]
    chk_eq('#74', '2014-02-21 带时分、不计入批次的记录（股票 计入 更新）', ';'.join('%s %s %s' % (r.sym, r.inc, r.upd) for r in odd_.itertuples()),
           '603636 2014-02-21 00:12:00 2024-10-09 15:59:00')
    s21_ = R74_[R74_.inc == B21_]
    chk('#74', '2021-07-30 批次记录数', len(s21_), '3069')
    for y_, n_ in ((2021, '1080'), (2022, '138'), (2023, '240'), (2024, '180'), (2025, '1210'), (2026, '221')):
        chk('#74', '2021-07-30 批次 更新年份 %d 的条数' % y_, (s21_.upd.dt.year == y_).sum(), n_)
    vc74_ = R74_.upd.dt.normalize().value_counts()
    chk_eq('#74', '更新戳最集中的 10 天（日期:条数）', ', '.join('%s:%d' % (k.date(), v) for k, v in vc74_.head(10).items()),
           '2015-10-27:3899, 2025-10-15:1220, 2024-09-27:1060, 2021-07-31:975, 2019-08-09:809, 2025-01-08:330, 2021-03-03:288, '
           '2025-10-10:266, 2020-12-04:239, 2023-04-25:132')
    chk('#74', '更新戳最集中的 10 天合计条数', vc74_.head(10).sum(), '9218')
    chk('#74', '更新戳最集中的 10 天占全部记录 %', 100 * vc74_.head(10).sum() / len(R74_), '71.4')
    chk('#74', '最集中的一天（2015-10-27）占全部记录 %', 100 * vc74_.iloc[0] / len(R74_), '30.2')
    chk('#74', '不同的更新日个数', len(vc74_), '709')
    lag74_ = (R74_.upd - R74_.inc).dt.total_seconds().to_numpy() / 86400.0
    lagE74_ = (R74_.upd - R74_.inc.clip(lower=DB74_)).dt.total_seconds().to_numpy() / 86400.0
    inw74_ = ((R74_.inc >= pd.Timestamp('2020-07-01')) & (R74_.inc <= pd.Timestamp('2022-12-30'))).to_numpy()
    chk('#74', '与 #60 核对：计入日期在测试窗口的记录数', inw74_.sum(), '4607')
    chk('#74', '与 #60 核对：其中更新晚于计入一年以上', (inw74_ & (lag74_ > 365)).sum(), '2505')
    # 每条记录的前一条（同一股票、按计入日期）、类别（批次优先于首条）
    same74_ = (R74_.sym == R74_.sym.shift(1)).to_numpy()
    l1_74 = R74_.code.str[:2].to_numpy(object); pl1_74 = np.r_[[None], l1_74[:-1]]
    chg74_ = same74_ & (l1_74 != pl1_74)
    kind74_ = np.select([(R74_.inc == B14_).to_numpy(), (R74_.inc == B21_).to_numpy(), ~same74_], ['batch2014', 'batch2021', 'first'], 'other')
    # 生效记录查找：同一股票中计入日期 <= 当天 00:00 的最后一条。键 = 股票序号 × 1e10 + 计入时刻（秒），按键二分查找
    sy74_ = sorted(R74_.sym.unique()); id74_ = {s: i for i, s in enumerate(sy74_)}
    rid74_ = R74_.sym.map(id74_).to_numpy(np.int64)
    rinc74_ = R74_.inc.to_numpy().astype('datetime64[s]').astype(np.int64); rupd74_ = R74_.upd.to_numpy().astype('datetime64[s]').astype(np.int64)
    assert rinc74_.min() > 0 and rinc74_.max() < 10 ** 10
    K74_ = rid74_ * 10 ** 10 + rinc74_
    assert (np.diff(K74_) > 0).all()
    E74_ = {'csi300': ('183300', '21.3', '39.8', '25.8', '13.0', '58.5', '83.9', '65.5', '6.54', '2.13', '3.45', '0.06', '24'),
            'csi800': ('488721', '19.1', '38.3', '24.6', '18.1', '56.0', '85.6', '65.2', '9.75', '2.09', '4.69', '0.08', '83')}
    for U_, e_ in E74_.items():
        z_ = _pz(U_, 'base'); c_ = z_['cut']; a0_ = int(c_[8])
        isym_ = np.array([re.search(r'(\d{6})', str(x)).group(1) for x in z_['inst'][a0_:]], dtype=object)
        assert all(s in id74_ for s in set(isym_)), '#74：有股票查不到行业记录'
        dsec_ = np.asarray(z_['dates']).astype('datetime64[s]').astype(np.int64)
        tday_ = np.repeat(dsec_, np.diff(c_))[a0_:]
        qid_ = np.array([id74_[s] for s in isym_], dtype=np.int64)
        ix_ = np.searchsorted(K74_, qid_ * 10 ** 10 + tday_, side='right') - 1
        assert (ix_ >= 0).all() and (rid74_[ix_] == qid_).all(), '#74：有股票日在首条记录之前'
        n_ = len(ix_); k_ = kind74_[ix_]; aft_ = rupd74_[ix_] > tday_
        pc_ = lambda m: 100.0 * float(np.mean(m))
        oc_ = (k_ == 'other') & chg74_[ix_]
        sus_ = oc_ & (lagE74_[ix_] > 365)
        chk('#74', '%s 611 天股票日数' % U_, n_, e_[0])
        chk('#74', '%s 2014 批次所管股票日 %%' % U_, pc_(k_ == 'batch2014'), e_[1])
        chk('#74', '%s 2021-07-30 批次所管股票日 %%' % U_, pc_(k_ == 'batch2021'), e_[2])
        chk('#74', '%s 该股首条记录所管股票日 %%' % U_, pc_(k_ == 'first'), e_[3])
        chk('#74', '%s 其他个股记录所管股票日 %%' % U_, pc_(k_ == 'other'), e_[4])
        chk('#74', '%s 所用记录最后修改晚于使用当天 %%' % U_, pc_(aft_), e_[5])
        chk('#74', '%s 所用记录更新戳晚于计入日期一年以上 %%' % U_, pc_(lag74_[ix_] > 365), e_[6])
        chk('#74', '%s 同上，从 max(计入, 2015-10-26) 起算 %%' % U_, pc_(lagE74_[ix_] > 365), e_[7])
        chk('#74', '%s 非批次、非首条且改变一级行业的个股记录所管 %%' % U_, pc_(oc_), e_[8])
        chk('#74', '%s 其中最后修改晚于当天 %%' % U_, pc_(oc_ & aft_), e_[9])
        chk('#74', '%s 其中从 max(计入, 首次载入) 起算晚一年以上 %%' % U_, pc_(sus_), e_[10])
        chk('#74', '%s 再其中计入日期在测试窗口内 %%' % U_, pc_(sus_ & inw74_[ix_]), e_[11])
        chk('#74', '%s 抽查样例条数（不同记录）' % U_, len(np.unique(ix_[sus_])), e_[12])
        if U_ == 'csi300':
            for s_, d_, e2_ in (('000100', '2019-04-22', '611'), ('600482', '2019-07-09', '368')):
                r_ = np.flatnonzero((R74_.sym == s_).to_numpy() & (R74_.inc == pd.Timestamp(d_)).to_numpy())
                assert len(r_) == 1
                chk('#74', 'csi300 样例 %s %s 所管测试股票日' % (s_, d_), int((ix_[sus_] == r_[0]).sum()), e2_)

# ---------- #75 跨机器的臂间耦合（CSI300，611 天；本机训练的 MASTER seeds 0、1 = preds/csi300_local_base.npz）
with _sec('#75'):
    zl75_ = np.load(os.path.join(ROOT, 'preds', 'csi300_local_base.npz')); zb75_ = _pz('csi300', 'base')
    assert list(zl75_['seeds']) == [0, 1] and zl75_['preds'].shape[0] == 2
    assert np.array_equal(zl75_['cut'], zb75_['cut']) and np.array_equal(zl75_['inst'], zb75_['inst']) and \
        np.array_equal(zl75_['dates'], zb75_['dates']) and np.array_equal(zl75_['labels'], zb75_['labels'], equal_nan=True), '#75：local_base 与 base 不对齐'
    c75_ = zb75_['cut']; a75_ = int(c75_[8])
    D75_ = {'local': _ric_days(zl75_['preds'], zb75_['labels'].astype(np.float64), c75_)[:, 8:],
            'base': _ric('csi300', 'base')[:, 8:], 'gat': _ric('csi300', 'graph_gat')[:, 8:], 'si': _ric('csi300', 'graph_gat_si')[:, 8:]}
    assert all(v.shape[1] == N_DAYS for v in D75_.values())

    def _crk75(P):   # 当日全部股票上的预测秩（去中心），只取窗口内的日子
        o = np.empty((P.shape[0], int(c75_[-1]) - a75_))
        for k in range(8, len(c75_) - 1):
            a, b = int(c75_[k]), int(c75_[k + 1]); r = stats.rankdata(P[:, a:b], axis=1); o[:, a - a75_:b - a75_] = r - r.mean(1, keepdims=True)
        return o
    st75_ = (c75_[8:-1] - a75_).astype(np.int64)

    def _prc75(x, y):   # 逐股预测秩相关：逐日截面 Spearman 的均值
        return float(np.mean(np.add.reduceat(x * y, st75_) / np.sqrt(np.add.reduceat(x * x, st75_) * np.add.reduceat(y * y, st75_))))
    W75_ = {'local': _crk75(zl75_['preds']), 'base': _crk75(zb75_['preds']), 'gat': _crk75(_pz('csi300', 'graph_gat')['preds'][:2]),
            'si': _crk75(_pz('csi300', 'graph_gat_si')['preds'][:2])}
    cr75_ = lambda x, y: float(np.corrcoef(x, y)[0, 1])
    for s_, e_ in ((0, ('0.066891', '0.064764', '+0.00213', '0.9803', '0.9938', '0.6744', '0.7237')),
                   (1, ('0.061954', '0.067845', '-0.00589', '0.9453', '0.9441', '0.6376', '0.5898'))):
        lo_, sv_ = D75_['local'][s_], D75_['base'][s_]
        chk('#75', 'seed %d 本机训练 MASTER 611 天 RankIC' % s_, lo_.mean(), e_[0])
        chk('#75', 'seed %d 服务器训练 MASTER 611 天 RankIC' % s_, sv_.mean(), e_[1])
        chk('#75', 'seed %d 本机 − 服务器' % s_, lo_.mean() - sv_.mean(), e_[2])
        chk('#75', 'seed %d 同种子跨机器 逐股预测秩相关' % s_, _prc75(W75_['local'][s_], W75_['base'][s_]), e_[3])
        chk('#75', 'seed %d 同种子跨机器 逐日 RankIC 相关' % s_, cr75_(lo_, sv_), e_[4])
        chk('#75', 'seed %d 本机对服务器其他 15 个种子 预测秩相关均值' % s_,
            np.mean([_prc75(W75_['local'][s_], W75_['base'][t]) for t in range(16) if t != s_]), e_[5])
        chk('#75', 'seed %d 本机对服务器其他 15 个种子 逐日 RankIC 相关均值' % s_,
            np.mean([cr75_(lo_, D75_['base'][t]) for t in range(16) if t != s_]), e_[6])
    chk('#75', '服务器不同种子之间 预测秩相关均值（seeds 0–5，15 对）',
        np.mean([_prc75(W75_['base'][a], W75_['base'][b]) for a, b in itertools.combinations(range(6), 2)]), '0.6978')
    chk('#75', '服务器不同种子之间 逐日 RankIC 相关均值（120 对）',
        np.mean([cr75_(D75_['base'][a], D75_['base'][b]) for a, b in itertools.combinations(range(16), 2)]), '0.7937')
    # 臂间耦合。元组：同机 r、同机差值 SD、跨机 r、跨机差值 SD、对服务器 MASTER 其他 15 个种子的 r 均值、同机逐股预测秩相关
    # （普通设计 seed 1 同机 r 为 0.80847：复核底稿与 SPEC5 写的 0.809 是 0.8085 再舍入的结果，台账 #75 写 0.808）
    for g_, nm_, s_, e_ in (('gat', '普通', 0, ('0.910', '0.07289', '0.910', '0.07307', '0.759', '0.8307')),
                            ('gat', '普通', 1, ('0.808', '0.09355', '0.832', '0.08744', '0.523', '0.7714')),
                            ('si', '对齐', 0, ('0.984', '0.03221', '0.982', '0.03419', '0.716', '0.9653')),
                            ('si', '对齐', 1, ('0.968', '0.03809', '0.909', '0.06280', '0.677', '0.9544'))):
        G_ = D75_[g_][s_]; lb_ = '%s设计 seed %d' % (nm_, s_)
        chk('#75', lb_ + ' 同机 逐日 RankIC 相关', cr75_(D75_['base'][s_], G_), e_[0])
        chk('#75', lb_ + ' 同机 逐日差 SD', np.std(G_ - D75_['base'][s_], ddof=1), e_[1])
        chk('#75', lb_ + ' 跨机 逐日 RankIC 相关', cr75_(D75_['local'][s_], G_), e_[2])
        chk('#75', lb_ + ' 跨机 逐日差 SD', np.std(G_ - D75_['local'][s_], ddof=1), e_[3])
        chk('#75', lb_ + ' 对服务器 MASTER 其他 15 个种子 r 均值', np.mean([cr75_(D75_['base'][t], G_) for t in range(16) if t != s_]), e_[4])
        chk('#75', lb_ + ' 同机 逐股预测秩相关', _prc75(W75_[g_][s_], W75_['base'][s_]), e_[5])

# ---------- #76 图 2 面板 (a)：对齐设计（真实图_si − MASTER）与普通设计（真实图 − MASTER）的子集均值分布（611 天，16 个种子穷举）
with _sec('#76'):
    # 元组：n → (对齐 5–95% 区间宽, 5% 分位, 95% 分位, 四分位距, 普通 5–95% 区间宽)；对齐子集为负的个数一律核 0
    E76_ = {'csi300': {3: ('0.00176', '+0.00207', '+0.00383', '0.00073', '0.01200'), 5: ('0.00127', '+0.00229', '+0.00356', '0.00054', '0.00882'),
                       8: ('0.00085', '+0.00249', '+0.00334', '0.00036', '0.00594')},
            'csi800': {3: ('0.00160', '+0.00253', '+0.00413', '0.00070', '0.00981'), 5: ('0.00116', '+0.00273', '+0.00389', '0.00049', '0.00730'),
                       8: ('0.00078', '+0.00291', '+0.00369', '0.00033', '0.00493')}}
    for U_, ee_ in E76_.items():
        bs_ = RK(U_, 'results_' + U_, 'base')
        al_ = RK(U_, 'results_SI' + U_[3:], 'graph_gat_si') - bs_
        pl_ = RK(U_, 'results_B' if U_ == 'csi300' else 'results_B800', 'graph_gat') - bs_
        for n_, e_ in ee_.items():
            cb_ = np.array(list(itertools.combinations(range(16), n_)))
            ma_, mp_ = al_[cb_].mean(1), pl_[cb_].mean(1)
            chk('#76', '%s n=%d 子集个数' % (U_, n_), len(cb_), {3: '560', 5: '4368', 8: '12870'}[n_])
            q_ = np.percentile(ma_, [5, 25, 75, 95])
            chk('#76', '%s 对齐 n=%d 5–95%% 区间宽' % (U_, n_), q_[3] - q_[0], e_[0])
            chk('#76', '%s 对齐 n=%d 5%% 分位' % (U_, n_), q_[0], e_[1])
            chk('#76', '%s 对齐 n=%d 95%% 分位' % (U_, n_), q_[3], e_[2])
            chk('#76', '%s 对齐 n=%d 四分位距' % (U_, n_), q_[2] - q_[1], e_[3])
            chk('#76', '%s 对齐 n=%d 子集为负个数' % (U_, n_), int((ma_ < 0).sum()), '0')
            qp_ = np.percentile(mp_, [5, 95])
            chk('#76', '%s 普通 n=%d 5–95%% 区间宽' % (U_, n_), qp_[1] - qp_[0], e_[4])
        chk('#76', '%s 对齐 n=16 均值（= #40）' % U_, al_.mean(), '+0.00292' if U_ == 'csi300' else '+0.00330')

# ---------- #78 设计阶段的匹配对照与正式匹配对照（2026-10-13 新增；设计阶段：experiments.csv 旧协议 619 天，seeds 0–9；正式：cwd 结果文件 611 天）
# 不读 r3_seed_registry.py 的输出；Pearson 用 np.corrcoef，p 按 t 分布手算
with _sec('#78'):
    E78_ = pd.read_csv(os.path.join(ROOT, 'experiments.csv'))
    E78_ = E78_[(E78_.universe == 'csi300') & (E78_.n_epoch == 40) & E78_.tag.isin(['graph_gat', 'graph_gat_rand'])]
    assert not E78_.duplicated(['tag', 'seed']).any(), '#78：设计阶段同一 tag、seed 有重复行'
    P78_ = E78_.pivot(index='seed', columns='tag', values='RankIC').loc[range(10)]
    assert P78_.notna().all().all(), P78_
    old78_ = (P78_['graph_gat'] - P78_['graph_gat_rand']).to_numpy(float)
    new78_ = (RK('csi300', 'results_B', 'graph_gat') - RK('csi300', 'results_B', 'graph_gat_rand'))[:10]
    chk('#78', '设计阶段（旧协议，619 天）seeds 0–9 匹配 real−rand 均值', old78_.mean(), '+0.00207')
    chk('#78', '设计阶段 seeds 0–9 匹配为正个数', (old78_ > 0).sum(), '7')
    chk('#78', '正式（611 天）seeds 0–9 匹配 real−rand 均值', new78_.mean(), '+0.00279')
    chk('#78', '正式 seeds 0–9 匹配为正个数', (new78_ > 0).sum(), '10')
    r78_ = float(np.corrcoef(old78_, new78_)[0, 1]); t78_ = r78_ * math.sqrt(8 / (1 - r78_ * r78_))
    chk('#78', '设计阶段与正式匹配增益 Pearson（n=10）', r78_, '0.648')
    chk('#78', '设计阶段与正式匹配增益 Pearson p（t 分布，8 自由度）', 2 * stats.t.sf(abs(t78_), 8), '0.043')

# ---------- #79 文献调查计数（2026-10-13 新增；第 25 篇 Tang 等改为无方法间检验）：从 paper/survey_seeds.csv 与 table_seeds.tex 重数
with _sec('#79'):
    S79_ = pd.read_csv(os.path.join(ROOT, 'paper', 'survey_seeds.csv'), encoding='utf-8-sig')
    assert len(S79_) == 25, len(S79_)
    t79_ = ~S79_['方法间显著性检验'].astype(str).str.strip().str.startswith('无')
    lv79_ = S79_.loc[t79_, '检验层面'].astype(str)
    # 2026-10-13 第八轮：第 7 篇 Zhang 等（CRSP）由无改为有检验（逐期序列）→ 有检验 10、仅时间序列 5（台账 #79 第八轮补记）
    chk('#79', '做了方法间检验的篇数（survey_seeds.csv）', int(t79_.sum()), '10')
    chk('#79', '其中跨训练（含种子层 + 时间序列）', int(lv79_.str.contains('种子层').sum()), '4')
    chk('#79', '其中仅时间序列层面', int(lv79_.str.contains('仅时间序列').sum()), '5')
    chk('#79', '其中跨评估点（资产×周期）', int(lv79_.str.contains('跨评估点').sum()), '1')
    chk('#79', '第 25 篇（Tang 等）记为无检验', int(not t79_.iloc[24]), '1')
    chk('#79', '第 7 篇（Zhang 等，CRSP）记为有检验（第八轮）', int(t79_.iloc[6]), '1')
    # 2026-10-13 第八轮：离散度（第 17 篇 Saly-Kaufmann 等 是 → 否）与训练次数归组的计数，按单元格开头的词数
    sp79_ = S79_['是否报告离散度'].astype(str).str.strip()
    chk('#79', '报告跨训练离散度（是）的篇数', int(sp79_.str.startswith('是').sum()), '11')
    chk('#79', '不报跨训练离散度（否）的篇数', int(sp79_.str.startswith('否').sum()), '12')
    chk('#79', '只部分报告（部分，仿真）的篇数', int(sp79_.str.startswith('部分').sum()), '1')
    chk('#79', '只报跨时段离散度的篇数', int(sp79_.str.startswith('仅跨时段').sum()), '1')
    gp79_ = S79_['归组（按主要比较所用次数）'].astype(str).str.strip()
    # 2026-10-13 第八轮补：QuantBench（第 11 篇）主表未写训练次数，40 余次只见于 §4.7 诊断，按编码说明 §四规则 7、§三.2 改 n.r.：1 或不报 9→10、≥20 5→4
    for g_, e_ in (('1 或不报', '10'), ('3', '5'), ('5', '4'), ('10', '2'), ('≥20', '4')):
        chk('#79', '训练次数归组「%s」的篇数' % g_, int((gp79_ == g_).sum()), e_)
    T79_ = [l for l in open(os.path.join(ROOT, 'paper', 'table_seeds.tex'), encoding='utf-8')
            if r'\cite{' in l and l.rstrip().endswith('\\\\') and not l.lstrip().startswith('%')]
    c79_ = [re.split(r'(?<!\\)&', l.rstrip()[:-2])[-1].strip() for l in T79_]
    assert len(c79_) == 25, len(c79_)
    chk('#79', '表 1 Test 列为 none 的篇数', sum(c == 'none' for c in c79_), '15')

# ---------- #80 普通设计与对齐设计的配对 95% t 区间（2026-10-13 新增，复核意见 P3；611 天，n=16，cwd 结果文件）
# 不读 analyze_B / analyze_SI 的输出；半宽 = t(0.975, 15) × SD / √16，手算（#40 节用 stats.t.interval，这里不用）
with _sec('#80'):
    for U_, rb_, e_ in (('csi300', 'results_B', ('-0.00082', '+0.00685', '0.00383', '0.00055', '6.96')),
                        ('csi800', 'results_B800', ('-0.00073', '+0.00567', '0.00320', '0.00050', '6.37'))):
        bs_ = RK(U_, 'results_' + U_, 'base')
        pl_ = RK(U_, rb_, 'graph_gat') - bs_
        al_ = RK(U_, 'results_SI' + U_[3:], 'graph_gat_si') - bs_
        q_ = stats.t.ppf(0.975, 15)
        hp_, ha_ = q_ * pl_.std(ddof=1) / 4, q_ * al_.std(ddof=1) / 4
        chk('#80', '%s 普通 graph_gat−MASTER 95%% 区间下限' % U_, pl_.mean() - hp_, e_[0])
        chk('#80', '%s 普通 graph_gat−MASTER 95%% 区间上限' % U_, pl_.mean() + hp_, e_[1])
        chk('#80', '%s 普通 95%% 区间半宽' % U_, hp_, e_[2])
        chk('#80', '%s 对齐 graph_gat_si−MASTER 95%% 区间半宽' % U_, ha_, e_[3])
        chk('#80', '%s 区间宽度比 普通/对齐' % U_, hp_ / ha_, e_[4])

# ---------- #81 #82 共用（2026-10-13 新增，补实验分析计划.md 第 6.1 节：从原始结果文件独立重算，不导入 analyze_split.py / analyze_backbone.py，不读 r3_out/）
# Pearson 用离差积手算；SD ddof=1；卡方区间 df=n−1；t p、t 区间、Fisher 区间手算；Wilcoxon 用 2^n 个符号组合的精确零分布（动态规划计数）；
# 方差比用经典 Pitman–Morgan 式：corr(d_x+d_y, d_x−d_y)，t = r·√((n−2)/(1−r²))，df=n−2，双侧；95% 区间对「var(d_x) = λ·var(d_y)」
# 的同一检验数值求根（brentq，不用分析脚本的闭式）；Holm 在此另写。自助区间依赖抽样流，只能按分析时的抽样方案重做（标签注明），不算独立。
import json as _js8, hashlib as _hl8
from scipy import optimize as _opt8


def _v8_daily(fp_):   # 服务器逐日文件（619 行）：返回 611 天均值（date >= 首日，断言恰 611 天、末日 2022-12-30）与 619 天均值
    g_ = pd.read_csv(fp_, float_precision='round_trip').sort_values('day')
    h_ = g_[g_.date >= D0]
    assert len(g_) == 619 and len(h_) == N_DAYS == 611 and h_.date.iloc[0] == D0 and h_.date.iloc[-1] == '2022-12-30', (fp_, len(g_), len(h_))
    return float(np.mean(h_.RIC.to_numpy())), float(np.mean(g_.RIC.to_numpy()))


def _v8_r(x_, y_):
    a_, b_ = x_ - x_.mean(), y_ - y_.mean()
    return float((a_ * b_).sum() / math.sqrt((a_ * a_).sum() * (b_ * b_).sum()))


def _v8_pair(x_, y_):
    d_ = x_ - y_; n_ = len(d_); m_ = float(d_.mean()); s_ = math.sqrt(float(((d_ - m_) ** 2).sum()) / (n_ - 1))
    r_ = _v8_r(x_, y_); z_, e_ = math.atanh(r_), stats.norm.ppf(0.975) / math.sqrt(n_ - 3)
    h_ = stats.t.ppf(0.975, n_ - 1) * s_ / math.sqrt(n_)
    return dict(mean=m_, sd=s_, sd_lo=s_ * math.sqrt((n_ - 1) / stats.chi2.ppf(0.975, n_ - 1)),
                sd_hi=s_ * math.sqrt((n_ - 1) / stats.chi2.ppf(0.025, n_ - 1)), r=r_, r_lo=math.tanh(z_ - e_), r_hi=math.tanh(z_ + e_),
                pos=int((d_ > 0).sum()), p=2 * stats.t.sf(abs(m_ / (s_ / math.sqrt(n_))), n_ - 1), ci_lo=m_ - h_, ci_hi=m_ + h_,
                rho=_v8_r(stats.rankdata(x_), stats.rankdata(y_)))


def _v8_wil(d_):   # 精确 Wilcoxon 符号秩（双侧）：p = min(1, 2·min(P(W+ ≤ w), P(W+ ≥ w)))；断言无零差、无并列
    a_ = np.abs(d_); n_ = len(d_)
    assert (a_ > 0).all() and len(np.unique(a_)) == n_
    w_ = int(round(stats.rankdata(a_)[d_ > 0].sum()))
    c_ = np.zeros(n_ * (n_ + 1) // 2 + 1); c_[0] = 1.0
    for k_ in range(1, n_ + 1):
        c_ = c_ + np.concatenate([np.zeros(k_), c_[:-k_]])
    c_ = c_ / 2.0 ** n_
    return min(1.0, 2 * min(c_[:w_ + 1].sum(), c_[w_:].sum()))


def _v8_pm(dx_, dy_):
    n_ = len(dx_); vr_ = float(dx_.var(ddof=1) / dy_.var(ddof=1))
    def t_(lam_):
        y_ = math.sqrt(lam_) * dy_; r_ = _v8_r(dx_ + y_, dx_ - y_)
        return r_ * math.sqrt((n_ - 2) / (1 - r_ * r_))
    tc_, u0_ = stats.t.ppf(0.975, n_ - 2), math.log(vr_)
    f_ = lambda u_: t_(math.exp(u_)) ** 2 - tc_ ** 2
    return dict(vr=vr_, p=2 * stats.t.sf(abs(t_(1.0)), n_ - 2), rdd=_v8_r(dx_, dy_),
                lo=math.exp(_opt8.brentq(f_, u0_ - 20, u0_, xtol=1e-13)), hi=math.exp(_opt8.brentq(f_, u0_, u0_ + 20, xtol=1e-13)))


def _v8_holm(p_):
    p_ = np.asarray(p_, float); m_ = len(p_); a_ = np.empty(m_); c_ = 0.0
    for k_, i_ in enumerate(np.argsort(p_)):
        c_ = max(c_, min(1.0, (m_ - k_) * p_[i_])); a_[i_] = c_
    return a_


def _v8_mark(vr_, ph_):   # 补实验分析计划.md 2.3(c)：Holm p<0.05 且比值>1 记 ↓；Holm p ≥ 0.05 记 =；Holm p<0.05 且比值<1 记 ↑
    return '=' if ph_ >= 0.05 else ('↓' if vr_ > 1 else '↑')


# ---------- #81 实验 4：拆分对齐（2026-10-13 新增；MASTER + 行业图 GAT 分支，CSI300，种子 0–15，611 天；读法 = 计划 2.5 节模式 6）
# 已有臂 base / plain（graph_gat）/ full（graph_gat_si）读 cwd（w611）结果文件（RK，本机推理）；新臂 init（graph_gat_init_si）/ stream（graph_gat_stream_si）
# 读 MASTER/results_SPLIT300/{tag}_{s}_daily.csv（服务器训练结束时记下的逐日值）按日期取 611 天。
with _sec('#81'):
    SP81_ = os.path.join(ROOT, 'results_SPLIT300')
    ps81_ = _js8.load(open(os.path.join(SP81_, '_check', 'PASS'), encoding='utf-8'))
    cj81_ = _js8.load(open(os.path.join(SP81_, 'CODE.json'), encoding='utf-8'))
    chk_eq('#81', '_check/PASS passed / 轮数', (ps81_['passed'], ps81_['epochs']), (True, 25))
    chk_eq('#81', '_check/PASS GPU / torch', (ps81_['gpu'], ps81_['torch']), ('NVIDIA GeForce RTX 5090', '2.9.1+cu128'))
    chk_eq('#81', '_check/PASS 逐位复现行（base、full、plain 的 seed 0）全部以「通过」开头 / 行数', (all(l_.startswith('通过') for l_ in ps81_['lines']), len(ps81_['lines'])), (True, 3))
    chk_eq('#81', 'CODE.json（正式任务代码）与 PASS 的代码 md5 相同', cj81_ == ps81_['code'], True)
    chk_eq('#81', '本机 MASTER/ 同名文件 md5 与 CODE.json 相同（%s）' % '、'.join(cj81_), all(
        _hl8.md5(open(os.path.join(ROOT, f_), 'rb').read()).hexdigest() == h_ for f_, h_ in cj81_.items()), True)
    V81_ = {'base': RK('csi300', 'results_csi300', 'base'), 'plain': RK('csi300', 'results_B', 'graph_gat'),
            'full': RK('csi300', 'results_SI300', 'graph_gat_si')}
    mx81_, bad81_, env81_ = 0.0, 0, set()
    for k_, tg_ in (('init', 'graph_gat_init_si'), ('stream', 'graph_gat_stream_si')):
        v_ = []
        for s_ in range(16):
            a6_, a9_ = _v8_daily(os.path.join(SP81_, '%s_%d_daily.csv' % (tg_, s_)))
            r_ = pd.read_csv(os.path.join(SP81_, '%s_%d.csv' % (tg_, s_)), dtype=str, keep_default_na=False).iloc[0]
            mx81_ = max(mx81_, abs(a9_ - float(r_.RankIC)))
            lg_ = open(os.path.join(SP81_, '%s_%d.log' % (tg_, s_)), encoding='utf-8', errors='ignore').read()
            env81_ |= set(re.findall(r'^\[split\] .*torch (\S+)，GPU ([^，]+)，', lg_, re.M))
            bad81_ += not (r_.tag == tg_ and int(r_.seed) == s_ and r_.universe == 'csi300' and r_.n_epoch == '25' and r_.stopped_at_epoch == '24'
                           and r_.graph_mode == 'gat' and r_.graph_level == '1' and r_.row_normalize == 'False' and r_.self_loop == 'False'
                           and r_.lam_trainable == 'True' and ('=== align_mode=%s ===' % k_) in lg_
                           and [int(x_) for x_ in re.findall(r'^Epoch (\d+),', lg_, re.M)] == list(range(25)))
            v_.append(a6_)
        V81_[k_] = np.array(v_)
    chk_range('#81', '新臂 32 个逐日文件 619 天均值 vs 结果文件 RankIC 最大差', mx81_, 0.0, 1e-12, '< 1e-12')
    chk('#81', '新臂 32 个任务中协议 / 配置列 / 日志 align_mode / 25 轮不符的个数', bad81_, '0')
    chk_eq('#81', '新臂日志 [split] 行的 torch / GPU（与 PASS 相同）', sorted(env81_), [('2.9.1+cu128', 'NVIDIA GeForce RTX 5090')])
    # 两种推理来源之差：已有臂本机预测库 619 天均值 vs 服务器原记录；seed 0 服务器重训（_check，权重逐位相同）逐日 611 天 vs w611
    for k_, d_, tg_, e1_, e2_ in (('base', 'results_csi300', 'base', '5.4e-07', '+3.9e-07'), ('plain', 'results_B', 'graph_gat', '5.8e-07', '-6.2e-07'),
                                  ('full', 'results_SI300', 'graph_gat_si', '4.9e-07', '+1.2e-07')):
        g_ = pd.read_csv(os.path.join(ROOT, 'preds', 'csi300_%s_daily.csv' % tg_), float_precision='round_trip')
        m9_ = np.array([g_[g_.seed == s_].RIC.mean() for s_ in range(16)])
        rc_ = np.array([float(pd.read_csv(os.path.join(RBS, d_, '%s_%d.csv' % (tg_, s_))).RankIC.iloc[0]) for s_ in range(16)])
        chk('#81', '%s 本机预测库 619 天均值 vs 服务器原记录 最大差（16 个种子）' % k_, np.abs(m9_ - rc_).max(), e1_)
        a6_, a9_ = _v8_daily(os.path.join(SP81_, '_check', '%s_repro_0_daily.csv' % tg_))
        chk('#81', '%s seed 0 服务器重训逐日 611 天 − w611 本机推理' % k_, a6_ - V81_[k_][0], e2_)
        chk_range('#81', '%s seed 0 服务器重训逐日 619 天均值 = 服务器原记录' % k_, abs(a9_ - rc_[0]), 0.0, 1e-12, '< 1e-12')
    for k_, e_ in (('base', ('0.06936', '0.00451')), ('plain', ('0.07237', '0.00447')), ('init', ('0.07244', '0.00470')),
                   ('stream', ('0.07247', '0.00400')), ('full', ('0.07227', '0.00456'))):
        chk('#81', '%s 611 天 RankIC 均值（16 个种子）' % k_, V81_[k_].mean(), e_[0])
        chk('#81', '%s 611 天 RankIC SD' % k_, V81_[k_].std(ddof=1), e_[1])
    # 臂 − base：均值、SD [卡方]、r [Fisher]、为正、t p、均值 t 区间、+0.002 所需种子数 [SD 取卡方两端]
    E81_ = {'plain': ('+0.00301', '0.00719', '0.00531', '0.01113', '-0.285', '-0.68', '+0.25', '13', '0.11', '-0.00082', '+0.00685', '104', '58', '246'),
            'init': ('+0.00308', '0.00227', '0.00168', '0.00352', '+0.879', '+0.68', '+0.96', '14', '7.0e-05', '+0.00187', '+0.00430', '13', '8', '27'),
            'stream': ('+0.00311', '0.00660', '0.00487', '0.01021', '-0.201', '-0.63', '+0.33', '13', '0.079', '-0.00041', '+0.00663', '88', '49', '207'),
            'full': ('+0.00292', '0.00103', '0.00076', '0.00160', '+0.974', '+0.93', '+0.99', '16', '1.0e-08', '+0.00236', '+0.00347', '5', '4', '8')}
    for k_, e_ in E81_.items():
        q_ = _v8_pair(V81_[k_], V81_['base'])
        for j_, (nm_, v_) in enumerate((('增益均值', q_['mean']), ('配对差 SD', q_['sd']), ('SD 卡方 95% 下限', q_['sd_lo']), ('SD 卡方 95% 上限', q_['sd_hi']),
                                         ('逐种子 Pearson r', q_['r']), ('r Fisher 95% 下限', q_['r_lo']), ('r Fisher 95% 上限', q_['r_hi']),
                                         ('增益为正的种子数', q_['pos']), ('配对 t p', q_['p']), ('均值 t 95% 下限', q_['ci_lo']), ('均值 t 95% 上限', q_['ci_hi']),
                                         ('+0.002 所需种子数', n_exact(q_['sd'], 0.002)), ('+0.002 所需种子数（SD 取卡方下端）', n_exact(q_['sd_lo'], 0.002)),
                                         ('+0.002 所需种子数（SD 取卡方上端）', n_exact(q_['sd_hi'], 0.002)))):
            chk('#81', '%s − base %s' % (k_, nm_), v_, e_[j_])
    # 差值方差之比（A–D 进 Holm；plain/full 为参照）
    D81_ = {k_: V81_[k_] - V81_['base'] for k_ in E81_}
    I81_ = np.random.default_rng(20261013).integers(0, 16, (5000, 16))
    R81_ = (('A', 'plain', 'init', ('10.00', '3.36', '29.79', '0.00011', '0.00032', '2.62', '32.23', '+0.00')),
            ('B', 'plain', 'stream', ('1.19', '0.98', '1.45', '0.079', '0.079', '1.06', '1.63', '+0.99')),
            ('C', 'init', 'full', ('4.84', '1.68', '13.97', '0.0045', '0.0091', '1.92', '11.50', '+0.25')),
            ('D', 'stream', 'full', ('40.76', '13.78', '120.53', '1.2e-08', '5.0e-08', '10.04', '120.71', '+0.12')),
            ('参照', 'plain', 'full', ('48.44', '16.44', '142.72', '3.7e-09', None, '14.00', '137.12', '+0.15')))
    Q81_ = [_v8_pm(D81_[x_], D81_[y_]) for _, x_, y_, _ in R81_]
    H81_ = _v8_holm([q_['p'] for q_ in Q81_[:4]])
    for i_, ((lb_, x_, y_, e_), q_) in enumerate(zip(R81_, Q81_)):
        bx_, by_ = D81_[x_][I81_].var(axis=1, ddof=1), D81_[y_][I81_].var(axis=1, ddof=1)
        assert (by_ > 0).all()
        bq_ = np.quantile(bx_ / by_, [0.025, 0.975])
        t_ = '%s var(d_%s)/var(d_%s)' % (lb_, x_, y_)
        chk('#81', t_ + ' 方差比', q_['vr'], e_[0])
        chk('#81', t_ + ' Pitman–Morgan 95% 下限（数值求根）', q_['lo'], e_[1])
        chk('#81', t_ + ' Pitman–Morgan 95% 上限（数值求根）', q_['hi'], e_[2])
        chk('#81', t_ + ' Pitman–Morgan p（经典式，df=14）', q_['p'], e_[3])
        if e_[4] is not None:
            chk('#81', t_ + ' Holm p（A–D 四个）', H81_[i_], e_[4])
            chk_eq('#81', t_ + ' 判定（2.3(c)）', _v8_mark(q_['vr'], H81_[i_]), {'A': '↓', 'B': '=', 'C': '↓', 'D': '↓'}[lb_])
        chk('#81', t_ + ' 自助 95% 下限（计划 2.3 的抽样：default_rng(20261013)，5000×16，共用）', bq_[0], e_[5])
        chk('#81', t_ + ' 自助 95% 上限（同上）', bq_[1], e_[6])
        chk('#81', t_ + ' 两差值的相关', q_['rdd'], e_[7])
    for k_, e_ in (('init', '0.316'), ('stream', '0.917'), ('full', '0.144')):
        chk('#81', '%s 配对差 SD / plain 配对差 SD' % k_, D81_[k_].std(ddof=1) / D81_['plain'].std(ddof=1), e_)
    chk('#81', 'SD 之比 A = √方差比', math.sqrt(Q81_[0]['vr']), '3.16')
    chk('#81', 'SD 之比 D = √方差比', math.sqrt(Q81_[3]['vr']), '6.38')
    # log 分解（仅描述）
    L81_ = [math.log(q_['vr']) for q_ in Q81_]
    chk('#81', 'ln(plain/full)', L81_[4], '3.880')
    chk('#81', 'ln A 占 ln(plain/full) 的百分比', 100 * L81_[0] / L81_[4], '59')
    chk('#81', 'ln B 占 ln(plain/full) 的百分比', 100 * L81_[1] / L81_[4], '4')
    chk('#81', 'ln A + ln B − ln(plain/full)', L81_[0] + L81_[1] - L81_[4], '-1.405')
    # 臂与臂之间的一致性检查（均值、SD、r、为正、t p）
    for x_, y_, e_ in (('init', 'plain', ('+0.00007', '0.00753', '-0.351', '7', '0.97')), ('stream', 'plain', ('+0.00009', '0.00132', '+0.957', '9', '0.78')),
                       ('full', 'init', ('-0.00017', '0.00225', '+0.882', '7', '0.77')), ('full', 'stream', ('-0.00019', '0.00655', '-0.169', '6', '0.91')),
                       ('full', 'plain', ('-0.00010', '0.00711', '-0.241', '7', '0.96'))):
        q_ = _v8_pair(V81_[x_], V81_[y_])
        for nm_, v_, ee_ in (('均值', q_['mean'], e_[0]), ('SD', q_['sd'], e_[1]), ('r', q_['r'], e_[2]), ('为正', q_['pos'], e_[3]), ('t p', q_['p'], e_[4])):
            chk('#81', '%s − %s %s' % (x_, y_, nm_), v_, ee_)

# ---------- #82 实验 5：换主干（2026-10-13 新增；GRU-221、Transformer-221 加纯容量分支，不对齐 _ffn / 对齐 _ffn_si，两池，种子 0–15，611 天；读法 = 计划 3.5 节「4 块全 ↓」）
# 基线读 cwd（w611）结果文件（RK，本机推理主值）；新臂读 MASTER/results_BB/results_BB{300,800}/daily/{bb}_{ffn,ffn_si}_{s}.csv 按日期取 611 天，
# 并与结果行的 RankIC_611 / RankIC 核对；敏感性基线读 MASTER/backup_server/daily_ic/{U}_{bb}.csv（服务器推理）同样取 611 天。
with _sec('#82'):
    BB82_ = os.path.join(ROOT, 'results_BB')
    md82_ = _hl8.md5(b''.join(open(os.path.join(ROOT, f_), 'rb').read() for f_ in ('baselines.py', 'base_model.py', 'master.py', 'run_backbone.py'))).hexdigest()
    chk_eq('#82', '本机 baselines.py+base_model.py+master.py+run_backbone.py 拼接 md5', md82_, '4d4010c7a4dbbea35b29a978b0ab2961')
    for U_ in ('csi300', 'csi800'):
        for sb_ in ('_check', '_pre'):
            z_ = _js8.load(open(os.path.join(BB82_, 'results_BB' + U_[3:], sb_, 'PASS.json'), encoding='utf-8'))
            chk_eq('#82', '%s %s/PASS.json passed / 主干 / train_days / md5 / GPU / torch' % (U_, sb_),
                   (z_['passed'], list(z_['backbones']), int(z_['train_days']), z_['code_md5'], z_['gpu'], z_['torch']),
                   (True, ['gru221', 'transformer221'], 0, md82_, 'NVIDIA GeForce RTX 5090', '2.9.1+cu128'))
            if sb_ == '_check':
                for bb_, nt_ in (('gru221', 10), ('transformer221', 29)):
                    x_ = z_['details'][bb_]
                    chk_eq('#82', '%s _check %s seed 0：四个指标逐位相等、权重张量 不同数/总数、轮数' % (U_, bb_),
                           (all(x_['equal'].values()), x_['weights']['n_diff'], x_['weights']['n'], x_['n_epoch'], x_['stopped_at_epoch']),
                           (True, 0, nt_, '25', '24'))
            else:
                chk_eq('#82', '%s _pre fails' % U_, z_['fails'], [])
                for bb_ in ('gru221', 'transformer221'):
                    x_ = z_['details'][bb_]
                    chk_eq('#82', '%s _pre %s：对齐且门控 0 的第 0 轮损失与 RankIC = 基线；不对齐门控 0 ≠ 基线' % (U_, bb_),
                           (x_[bb_ + '_ffn_si_g0']['train_loss_ep0'] == x_[bb_]['train_loss_ep0'], x_[bb_ + '_ffn_si_g0']['RankIC'] == x_[bb_]['RankIC'],
                            x_[bb_ + '_ffn_g0']['RankIC'] == x_[bb_]['RankIC']), (True, True, False))
    # 期望值：块 → (均值 基线/不对齐/对齐, SD 基线/不对齐/对齐), 设计 → 17 项, 比值 → 8 项, 一致性 → 4 项, 服务器基线最大差, 服务器基线方差比 / Holm
    E82_ = {('csi300', 'gru221'): dict(
                arm=(('0.05653', '0.05655', '0.05691'), ('0.00447', '0.00291', '0.00439')),
                ffn=('+0.00002', '0.00537', '0.00397', '0.00831', '-0.01', '-0.51', '+0.49', '+0.12', '9', '0.99', '0.94', '-0.00284', '+0.00288', '59', '33', '138', '0.00534', '58'),
                ffn_si=('+0.00038', '0.00103', '0.00076', '0.00160', '+0.97', '+0.92', '+0.99', '+0.95', '11', '0.16', '0.12', '-0.00017', '+0.00093', '5', '4', '8', '0.00627', '80'),
                vr=('27.0', '5.20', '9.2', '79.5', '1.8e-07', '1.8e-07', '10.1', '64.2'), con=('+0.00036', '0.00530', '0.79', '7'), gap='2.0e-07', srv=('27.0', '1.8e-07')),
            ('csi300', 'transformer221'): dict(
                arm=(('0.06596', '0.06569', '0.06594'), ('0.00393', '0.00376', '0.00395')),
                ffn=('-0.00027', '0.00213', '0.00158', '0.00330', '+0.85', '+0.61', '+0.95', '+0.84', '4', '0.62', '0.32', '-0.00140', '+0.00087', '12', '8', '24', '0.00544', '60'),
                ffn_si=('-0.00002', '0.00023', '0.00017', '0.00036', '+1.00', '+0.99', '+1.00', '+0.99', '9', '0.74', '0.78', '-0.00015', '+0.00011', '3', '3', '3', '0.00557', '63'),
                vr=('82.5', '9.08', '29.1', '233.8', '5.7e-11', '2.3e-10', '20.0', '212.1'), con=('+0.00025', '0.00207', '0.64', '12'), gap='5.9e-07', srv=('82.5', '2.3e-10')),
            ('csi800', 'gru221'): dict(
                arm=(('0.05033', '0.05068', '0.05070'), ('0.00439', '0.00336', '0.00435')),
                ffn=('+0.00035', '0.00416', '0.00308', '0.00644', '+0.45', '-0.06', '+0.77', '+0.32', '9', '0.74', '0.86', '-0.00187', '+0.00257', '36', '21', '84', '0.00553', '62'),
                ffn_si=('+0.00037', '0.00064', '0.00047', '0.00099', '+0.99', '+0.97', '+1.00', '+0.98', '10', '0.034', '0.044', '+0.00003', '+0.00071', '4', '3', '5', '0.00618', '77'),
                vr=('42.5', '6.52', '15.6', '115.6', '3.0e-09', '6.0e-09', '16.6', '95.4'), con=('+0.00002', '0.00394', '0.98', '8'), gap='9.1e-08', srv=('42.5', '6.0e-09')),
            ('csi800', 'transformer221'): dict(
                arm=(('0.05539', '0.05521', '0.05536'), ('0.00327', '0.00329', '0.00327')),
                ffn=('-0.00018', '0.00191', '0.00141', '0.00296', '+0.83', '+0.57', '+0.94', '+0.83', '7', '0.71', '0.78', '-0.00120', '+0.00084', '10', '7', '20', '0.00464', '45'),
                ffn_si=('-0.00003', '0.00021', '0.00016', '0.00033', '+1.00', '+0.99', '+1.00', '+1.00', '7', '0.59', '0.78', '-0.00014', '+0.00008', '3', '3', '3', '0.00463', '44'),
                vr=('82.1', '9.06', '27.6', '243.9', '1.1e-10', '3.4e-10', '34.0', '229.4'), con=('+0.00015', '0.00194', '0.76', '9'), gap='1.5e-07', srv=('82.1', '3.4e-10'))}
    NM82_ = ('增益均值', '配对差 SD', 'SD 卡方 95% 下限', 'SD 卡方 95% 上限', '逐种子 Pearson r', 'r Fisher 95% 下限', 'r Fisher 95% 上限', 'Spearman',
             '增益为正的种子数', '配对 t p', 'Wilcoxon p（精确）', '均值 t 95% 下限', '均值 t 95% 上限', '+0.002 所需种子数',
             '+0.002 所需种子数（SD 取卡方下端）', '+0.002 所需种子数（SD 取卡方上端）', '独立随机流 SD（两臂方差相加）', '独立随机流 +0.002 所需种子数')
    rng82_ = np.random.default_rng(20261012)   # analyze_backbone.py 的抽样方案：一个生成器，四块依次各 5000 次 integers(0, 16, 16)
    P82_, PS82_, VR82_ = [], [], []
    for (U_, bb_), E_ in E82_.items():
        od_ = os.path.join(BB82_, 'results_BB' + U_[3:])
        b_ = RK(U_, 'results_' + U_, bb_)
        A_, mx_, bad_, envs_ = {}, 0.0, 0, set()
        for w_ in ('ffn', 'ffn_si'):
            v_ = []
            for s_ in range(16):
                r_ = pd.read_csv(os.path.join(od_, '%s_%s_%d.csv' % (bb_, w_, s_)), dtype=str, keep_default_na=False).iloc[0]
                a6_, a9_ = _v8_daily(os.path.join(od_, 'daily', '%s_%s_%d.csv' % (bb_, w_, s_)))
                mx_ = max(mx_, abs(a6_ - float(r_.RankIC_611)), abs(a9_ - float(r_.RankIC)))
                envs_.add((r_.code_md5, r_.gpu, r_.torch))
                bad_ += not (r_.universe == U_ and r_.tag == '%s_%s' % (bb_, w_) and int(r_.seed) == s_ and r_.n_epoch == '25' and r_.stopped_at_epoch == '24'
                             and float(r_.lr) == 1e-5 and r_.arm == w_ and r_.shared_init == str(w_ == 'ffn_si') and float(r_.gate_init) == 0.1
                             and float(r_.ffn_dropout) == 0.5 and r_.frozen_gate == 'False' and r_.train_days == '0' and r_.n_days_611 == '611'
                             and r_.first_day_611 == D0 and r_.branch_gen_seed == (str(s_ + 7919) if w_ == 'ffn_si' else ''))
                v_.append(a6_)
            A_[w_] = np.array(v_)
        t0_ = '%s %s' % (U_, bb_)
        chk_range('#82', t0_ + ' 新臂 32 个逐日文件 611 / 619 天均值 vs 结果行 RankIC_611 / RankIC 最大差', mx_, 0.0, 1e-12, '< 1e-12')
        chk('#82', t0_ + ' 新臂 32 行中协议列不符的个数', bad_, '0')
        chk_eq('#82', t0_ + ' 新臂代码 md5 / GPU / torch', sorted(envs_), [(md82_, 'NVIDIA GeForce RTX 5090', '2.9.1+cu128')])
        g_ = pd.read_csv(os.path.join(RBS, 'daily_ic', '%s_%s.csv' % (U_, bb_)), float_precision='round_trip')
        g_ = g_[g_.date >= D0]
        assert all(len(g_[g_.seed == s_]) == N_DAYS for s_ in range(16))
        bs_ = np.array([g_[g_.seed == s_].RIC.mean() for s_ in range(16)])
        chk('#82', t0_ + ' 基线：服务器推理 daily_ic 611 天 vs w611 本机推理 最大差', np.abs(bs_ - b_).max(), E_['gap'])
        for j_, x_ in enumerate((b_, A_['ffn'], A_['ffn_si'])):
            chk('#82', t0_ + ' %s 611 天 RankIC 均值' % ('基线', '不对齐', '对齐')[j_], x_.mean(), E_['arm'][0][j_])
            chk('#82', t0_ + ' %s 611 天 RankIC SD' % ('基线', '不对齐', '对齐')[j_], x_.std(ddof=1), E_['arm'][1][j_])
        for w_ in ('ffn', 'ffn_si'):
            q_ = _v8_pair(A_[w_], b_)
            sdi_ = math.sqrt(A_[w_].var(ddof=1) + b_.var(ddof=1))
            vals_ = (q_['mean'], q_['sd'], q_['sd_lo'], q_['sd_hi'], q_['r'], q_['r_lo'], q_['r_hi'], q_['rho'], q_['pos'], q_['p'], _v8_wil(A_[w_] - b_),
                     q_['ci_lo'], q_['ci_hi'], n_exact(q_['sd'], 0.002), n_exact(q_['sd_lo'], 0.002), n_exact(q_['sd_hi'], 0.002), sdi_, n_exact(sdi_, 0.002))
            for nm_, v_, e_ in zip(NM82_, vals_, E_[w_]):
                chk('#82', '%s %s − 基线 %s' % (t0_, {'ffn': '不对齐 _ffn', 'ffn_si': '对齐 _ffn_si'}[w_], nm_), v_, e_)
        du_, da_ = A_['ffn'] - b_, A_['ffn_si'] - b_
        q_ = _v8_pm(du_, da_)
        bt_ = []
        for _ in range(5000):
            i_ = rng82_.integers(0, 16, 16)
            if da_[i_].var(ddof=1) > 0:
                bt_.append(du_[i_].var(ddof=1) / da_[i_].var(ddof=1))
        P82_.append(q_['p']); VR82_.append(q_['vr'])
        PS82_.append(_v8_pm(A_['ffn'] - bs_, A_['ffn_si'] - bs_))
        e_ = E_['vr']
        chk('#82', t0_ + ' 方差比 var(d_不对齐)/var(d_对齐)', q_['vr'], e_[0])
        chk('#82', t0_ + ' SD 之比', math.sqrt(q_['vr']), e_[1])
        chk('#82', t0_ + ' Pitman–Morgan 95% 下限（数值求根）', q_['lo'], e_[2])
        chk('#82', t0_ + ' Pitman–Morgan 95% 上限（数值求根）', q_['hi'], e_[3])
        chk('#82', t0_ + ' Pitman–Morgan p（经典式，df=14）', q_['p'], e_[4])
        chk('#82', t0_ + ' 自助 95% 下限（analyze_backbone.py 的抽样：default_rng(20261012)，四块依次各 5000 次）', np.quantile(bt_, 0.025), e_[6])
        chk('#82', t0_ + ' 自助 95% 上限（同上）', np.quantile(bt_, 0.975), e_[7])
        dd_ = A_['ffn_si'] - A_['ffn']; qd_ = _v8_pair(A_['ffn_si'], A_['ffn'])
        for nm_, v_, ee_ in (('均值', qd_['mean'], E_['con'][0]), ('SD', qd_['sd'], E_['con'][1]), ('t p', qd_['p'], E_['con'][2]), ('>0 个数', qd_['pos'], E_['con'][3])):
            chk('#82', t0_ + ' 一致性：对齐 − 不对齐 ' + nm_, v_, ee_)
    H82_ = _v8_holm(P82_); HS82_ = _v8_holm([q_['p'] for q_ in PS82_])
    for i_, ((U_, bb_), E_) in enumerate(E82_.items()):
        t0_ = '%s %s' % (U_, bb_)
        chk('#82', t0_ + ' Holm p（族 = 4 块）', H82_[i_], E_['vr'][5])
        chk_eq('#82', t0_ + ' 判定（2.3(c)）', _v8_mark(VR82_[i_], H82_[i_]), '↓')
        chk('#82', t0_ + ' 敏感性：基线改用服务器推理时的方差比', PS82_[i_]['vr'], E_['srv'][0])
        chk('#82', t0_ + ' 敏感性：基线改用服务器推理时的 Holm p', HS82_[i_], E_['srv'][1])
        chk_eq('#82', t0_ + ' 敏感性下的判定', _v8_mark(PS82_[i_]['vr'], HS82_[i_]), '↓')
    # 对照：MASTER 上同一比较（纯容量分支；w611 results_E300 / E800，即 #44 #45），只列出
    for U_, d_, e_ in (('csi300', 'results_E300', {'base_ffn': ('+0.00086', '0.00637', '-0.04', '8', '82'), 'base_ffn_si': ('+0.00017', '0.00064', '+0.99', '13', '4')}),
                       ('csi800', 'results_E800', {'base_ffn': ('-0.00042', '0.00537', '+0.53', '8', '59'), 'base_ffn_si': ('-0.00018', '0.00062', '+0.99', '9', '4')})):
        b_ = RK(U_, 'results_' + U_, 'base')
        for tg_, ee_ in e_.items():
            q_ = _v8_pair(RK(U_, d_, tg_), b_)
            for nm_, v_, x_ in (('均值', q_['mean'], ee_[0]), ('SD', q_['sd'], ee_[1]), ('r', q_['r'], ee_[2]), ('为正', q_['pos'], ee_[3]),
                                ('+0.002 所需种子数', n_exact(q_['sd'], 0.002), ee_[4])):
                chk('#82', '对照 MASTER %s %s − base %s' % (U_, tg_, nm_), v_, x_)

# ---------- 汇总
R = pd.DataFrame(OUT, columns=['台账', '项目', '台账值', '重算值', '状态']); R.to_csv('verify_report.csv', index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(R.to_string(index=False))
print('\n功效表：近似法（台账） vs 精确非中心 t 法（最少 / 中位 / 最多）')
for (U, dd), v in EXACT.items(): print('  %s Δ=%.3f 精确 %s' % (U, dd, v))
bad = R[R.状态 == '**不一致**']
miss = R[R.状态 == '缺少文件']
# 2026-10-10：「共核对」行（repro_check.py 解析的那一行）末尾加计缺少文件数；前半段格式不变，旧的「不一致 (\d+)」解析照常可用
print('\n共核对 %d 项：OK %d，不一致 %d，信息 %d，缺少文件 %d' % (len(R), (R.状态 == 'OK').sum(), len(bad), (R.状态 == '信息').sum(), len(miss)))
# 2026-10-10：单列不一致与缺少文件的行，并在最后一行分别计数
if len(bad) or len(miss):
    print('\n不一致 / 缺少文件 的行：'); print(pd.concat([bad, miss]).to_string(index=False))
print('\n汇总（窗口 %d 天，首日 %s）：OK %d，不一致 %d，缺少文件 %d，信息 %d，合计 %d' % (
    N_DAYS, D0, (R.状态 == 'OK').sum(), len(bad), len(miss), (R.状态 == '信息').sum(), len(R)), flush=True)
if len(miss) or len(bad):   # 2026-10-10（复核者意见）：缺少文件即失败，退出码 1——缺台账输入的运行不能被当作「通过」
    # 2026-10-11：611 天台账核对中任何「不一致」也以退出码 1 结束（报告已写出；repro_check.py 仍按「共核对」汇总行判定）
    sys.exit('verify_all.py：%d 行不一致、%d 行缺少文件，退出码 1' % (len(bad), len(miss)))
