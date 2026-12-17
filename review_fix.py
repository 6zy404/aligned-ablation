"""回应审阅意见的三项补充计算（2026-09-22，本机 CPU）：
  一、主结果的多重比较校正（Holm 与 BH），分 RankIC 家族与回测家族；
  二、逐日检验误判率的 Wilson 95% 置信区间（每个股票池 840 对「同方法不同种子」的比较）；
  三、真实图 / 打乱图 / 原版 MASTER 的参数量核对（打乱图与真实图必须逐一相同）。
输入：D_pairs.csv（逐日检验）、backup_server 的结果文件、robust_metrics.csv；不训练、不用 GPU。
输出 review_fix_output.txt。
2026-10-11：脚本本身不含窗口假设（只读当前目录下的结果文件），611 天在镜像中原样运行：
  cd w611 && PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 python ../review_fix.py
  （输出 w611/review_fix_output.txt、w611/review_fix_misjudge.csv；台账 #43 #61）。在 MASTER/ 下运行仍得 619 天结果，逻辑未改。"""
import numpy as np, pandas as pd, torch
from scipy import stats
from master import MASTERModel
from industry_graph import IndustryGraph

out = open('review_fix_output.txt', 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

R = 'backup_server'
RK = lambda U, d, tag: np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (R, d, tag, s)).RankIC.iloc[0]) for s in range(16)])

# ---------- 一、多重比较校正 ----------
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, k in enumerate(o):
        run = max(run, (len(ps) - i) * ps[k]); adj[k] = min(run, 1.0)
    return adj
def bh(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 1.0
    for i, k in enumerate(o[::-1]):
        run = min(run, len(ps) / (len(ps) - i) * ps[k]); adj[k] = run
    return adj

say('=== 一、多重比较校正（双侧配对 t 检验，n=16）===')
fam = []
for U, rb in (('csi300', 'results_B'), ('csi800', 'results_B800')):
    g, r, b = RK(U, rb, 'graph_gat'), RK(U, rb, 'graph_gat_rand'), RK(U, 'results_' + U, 'base')
    si, rsi = RK(U, 'results_SI' + U[3:], 'graph_gat_si'), RK(U, 'results_SI' + U[3:], 'graph_gat_rand_si')
    for nm, d in (('真实图−打乱图', g - r), ('真实图_si−MASTER', si - b), ('打乱图_si−MASTER', rsi - b)):
        fam.append((U, nm, d.mean(), stats.ttest_1samp(d, 0).pvalue))
ps = np.array([f[3] for f in fam])
ha, ba = holm(ps), bh(ps)
say('%-8s %-18s %10s %12s %12s %12s' % ('股票池', '比较', '均值', '原始 p', 'Holm 校正', 'BH 校正'))
for (U, nm, m, p), h_, b_ in zip(fam, ha, ba):
    say('%-8s %-18s %+10.5f %12.2g %12.2g %12.2g' % (U, nm, m, p, h_, b_))
say('→ RankIC 家族共 %d 个检验；Holm 校正后仍显著的有 %d 个（α=0.05）' % (len(ps), (ha < .05).sum()))

M = pd.read_csv('robust_metrics.csv')
say('\n回测家族（年化超额，逐种子配对）：')
fam2 = []
for U in ('csi300', 'csi800'):
    d_ = M[M.universe == U].set_index(['group', 'seed']).ann
    for a_, b_ in (('real', 'rand'), ('real_si', 'base'), ('rand_si', 'base')):
        dd = np.array([d_[(a_, s)] - d_[(b_, s)] for s in range(16)])
        fam2.append((U, '%s−%s' % (a_, b_), dd.mean(), stats.ttest_1samp(dd, 0).pvalue))
ps2 = np.array([f[3] for f in fam2]); h2, b2 = holm(ps2), bh(ps2)
say('%-8s %-18s %10s %12s %12s %12s' % ('股票池', '比较', '年化差 pp', '原始 p', 'Holm 校正', 'BH 校正'))
for (U, nm, m, p), x, y in zip(fam2, h2, b2):
    say('%-8s %-18s %+10.2f %12.2g %12.2g %12.2g' % (U, nm, 100 * m, p, x, y))
say('→ 回测家族共 %d 个检验；Holm 校正后仍显著的有 %d 个' % (len(ps2), (h2 < .05).sum()))

# ---------- 二、误判率的置信区间 ----------
# 2026-10-11 注：这里的 Wilson 区间把 840 对当作独立试验，而每个种子进入 15 对，区间偏窄，已作废（审计清单 #59，台账 #43 #54）。
# 保留计算只为对照与复现旧输出；论文表 7 的区间改用 r3_table7.py 的种子同步自助区间（r3_out/table7_intervals.csv），
# 本节写出的 review_fix_misjudge.csv 只为 paper_results_tables.py 提供拒绝比例的点估计（rate 列）。
say('\n=== 二、逐日检验对「同方法不同种子」的误判率（名义水平 5%）与 Wilson 95% 区间 ===')
D = pd.read_csv('D_pairs.csv')
say('比较对总数：%s' % D.groupby(['universe', 'metric']).size().to_dict())
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
say('%-8s %-6s %-12s %6s %8s %18s' % ('股票池', '指标', '检验', '显著数', '比例', 'Wilson 95% 区间'))
rows = []
for (U, met), g in D.groupby(['universe', 'metric']):
    n = len(g)
    for col, nm in (('p_t', '朴素 t'), ('p_w', 'Wilcoxon'), ('p_dm', 'DM-HAC(5)')):
        k = int((g[col] < 0.05).sum()); lo, hi = wilson(k, n)
        say('%-8s %-6s %-12s %6d %7.1f%% %8.1f%% – %.1f%%' % (U, met, nm, k, 100 * k / n, 100 * lo, 100 * hi))
        rows.append(dict(universe=U, metric=met, test=nm, n=n, sig=k, rate=k / n, lo=lo, hi=hi))
pd.DataFrame(rows).to_csv('review_fix_misjudge.csv', index=False)

# ---------- 三、参数量核对 ----------
say('\n=== 三、参数量核对（CPU 构建，不加载权重）===')
KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=None, seed=0,
          train_stop_loss_thred=0.95, save_path='preSI', save_prefix='t')
n_par = lambda m: sum(p.numel() for p in m.model.parameters())
base = MASTERModel(**KW)
real = MASTERModel(industry_graph=IndustryGraph('industry_raw.csv', level=1), graph_kwargs=dict(row_normalize=False, self_loop=False),
                   use_graph=True, graph_mode='gat', gate_init=0.1, **KW)
rand = MASTERModel(industry_graph=IndustryGraph('industry_raw.csv', level=1, shuffle_seed=42), graph_kwargs=dict(row_normalize=False, self_loop=False),
                   use_graph=True, graph_mode='gat', gate_init=0.1, **KW)
nb, nr, nd = n_par(base), n_par(real), n_par(rand)
say('原版 MASTER：%d 个参数' % nb)
say('真实行业图：%d 个参数（比原版多 %d，占 %.2f%%）' % (nr, nr - nb, 100 * (nr - nb) / nb))
say('打乱行业图：%d 个参数' % nd)
say('真实图与打乱图参数量是否相同：%s；参数名集合是否相同：%s' % (
    nr == nd, set(real.model.state_dict()) == set(rand.model.state_dict())))
say('两者唯一差别：邻接矩阵在每个交易日按 shuffle_seed 在当天股票内部置换行业标签（行业个数与各行业股票数不变）')
out.close()
