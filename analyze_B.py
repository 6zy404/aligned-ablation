"""B：统一协议下重跑的 GAT / SWA 两个假信号案例。
数据：backup_server/results_B/{graph_gat,base_swa}_{seed}.csv；基线 backup_server/results_csi300/base_{seed}.csv。
先核对：base_swa 的「最终权重」成绩必须与基线逐位相同（SWA 只在训练后额外评一次平均权重）。"""
import os, numpy as np, pandas as pd
from scipy import stats

R, B0 = 'backup_server/results_B', 'backup_server/results_csi300'
rd = lambda p: pd.read_csv(p).iloc[0]
base = pd.DataFrame([rd('%s/base_%d.csv' % (B0, s)) for s in range(16)])
has = lambda tag: all(os.path.exists('%s/%s_%d.csv' % (R, tag, s)) for s in range(16))


def n_needed(sd, dd):
    return next((n for n in range(3, 3000) if 1 - stats.t.cdf(stats.t.ppf(0.975, n - 1) - dd / (sd / np.sqrt(n)), n - 1) >= 0.8), None)


def report(name, d, old):
    d = np.asarray(d, float)
    print('  %-24s 均值 %+.5f  更优 %2d/16  配对 t p=%.3g  Wilcoxon p=%.3g  差值SD %.5f' % (name, d.mean(), (d > 0).sum(),
          stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue, d.std(ddof=1)))
    print('  %-24s 前 n 个种子的均值：%s   （旧协议：%s）' % ('', '  '.join('n=%d %+.5f' % (n, d[:n].mean()) for n in (3, 5, 8, 16)), old))
    if d.mean() > 0:
        print('  %-24s 按此效应与差值 SD，80%% 功效需 %s 个种子' % ('', n_needed(d.std(ddof=1), d.mean())))


if has('base_swa'):
    swa = pd.DataFrame([rd('%s/base_swa_%d.csv' % (R, s)) for s in range(16)])
    print('=== SWA：核对最终权重与基线 ===')
    mx = max(abs(swa.RankIC - base.RankIC).max(), abs(swa.IC - base.IC).max())
    print('  最终权重 vs 基线 最大差 %.1e  -> %s' % (mx, 'OK' if mx < 1e-6 else '**不一致，SWA 运行改变了训练，停止**'))
    assert mx < 1e-6
    print('=== SWA 效应（同一次运行内：SWA 平均权重 − 最终权重）===')
    report('RankIC', swa.swa_RankIC.astype(float) - swa.RankIC, 'n=3 +0.00302 → n=16 +0.00099，p=0.105')
    report('IC', swa.swa_IC.astype(float) - swa.IC, '—')

if has('graph_gat'):
    gat = pd.DataFrame([rd('%s/graph_gat_%d.csv' % (R, s)) for s in range(16)])
    print('\n=== GAT 行业图 − 基线（同种子配对）===')
    print('  graph_mode %s | 门控 λ 均值 %.4f（范围 %.4f–%.4f）' % (gat.graph_mode.unique(), gat.lam.mean(), gat.lam.min(), gat.lam.max()))
    report('RankIC', gat.RankIC - base.RankIC, 'n=5 +0.00522 → n=16 +0.00233，p=0.147')
    report('IC', gat.IC - base.IC, '—')

if has('graph_gat_rand'):
    rnd = pd.DataFrame([rd('%s/graph_gat_rand_%d.csv' % (R, s)) for s in range(16)])
    print('\n=== 随机图 GAT − 基线 / 真实图 − 随机图 ===')
    report('随机图−基线 RankIC', rnd.RankIC - base.RankIC, '真实图与随机图均 +0.00233（n=10）')
    report('真实图−随机图 RankIC', gat.RankIC - rnd.RankIC, '—')
