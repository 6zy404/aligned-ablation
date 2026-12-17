"""F：种子方差来自「初始化」还是「数据顺序」。gru158 / CSI300 / 统一协议。
组 I：顺序种子固定 0，初始化种子 0..7；组 O：初始化种子固定 0，顺序种子 0..7；对照：原 16 个种子（两者同时变）。
先核对 (0,0) 与原 seed 0 逐位相同，否则 order_seed 改动破坏了默认行为，后续全部作废。"""
import numpy as np, pandas as pd
from scipy import stats

F = 'backup_server/results_F/gru158_Fo%d_%d.csv'        # % (顺序, 初始化)
I = pd.concat([pd.read_csv(F % (0, i)) for i in range(8)])
O = pd.concat([pd.read_csv(F % (o, 0)) for o in range(8)])
B = pd.concat([pd.read_csv('backup_server/results_csi300/gru158_%d.csv' % s) for s in range(16)])

r00, r0 = I.iloc[0].RankIC, B.iloc[0].RankIC
print('=== 核对 (初始化 0, 顺序 0) 与原 seed 0 ===')
print('F 中 %.10f | 原 %.10f | 差 %.1e  -> %s' % (r00, r0, abs(r00 - r0), 'OK' if abs(r00 - r0) < 1e-7 else '**不一致，停止**'))
assert abs(r00 - r0) < 1e-7
print('n_epoch: I %s  O %s' % (I.n_epoch.unique(), O.n_epoch.unique()))


def sd_ci(x, level=0.95):
    n = len(x); s = x.std(ddof=1)
    lo = s * np.sqrt((n - 1) / stats.chi2.ppf(1 - (1 - level) / 2, n - 1))
    hi = s * np.sqrt((n - 1) / stats.chi2.ppf((1 - level) / 2, n - 1))
    return s, lo, hi


for m in ('RankIC', 'IC'):
    print('\n=== %s ===' % m)
    rows = [('只换初始化（顺序固定）', I[m].values), ('只换日期顺序（初始化固定）', O[m].values),
            ('两者同时换：原 seed 0–7', B[m].values[:8]), ('两者同时换：原 seed 0–15', B[m].values)]
    for name, x in rows:
        s, lo, hi = sd_ci(x)
        print('  %-26s n=%2d  均值 %.5f  标准差 %.5f（95%% CI %.5f–%.5f）' % (name, len(x), x.mean(), s, lo, hi))
    vi, vo, vb = I[m].var(ddof=1), O[m].var(ddof=1), B[m].var(ddof=1)
    print('  方差：初始化 %.2e + 顺序 %.2e = %.2e  vs  两者同时 %.2e（比值 %.2f）' % (vi, vo, vi + vo, vb, (vi + vo) / vb))
    ratio = vi / vo
    lo = ratio / stats.f.ppf(0.975, 7, 7); hi = ratio / stats.f.ppf(0.025, 7, 7)
    print('  方差比 初始化/顺序 = %.2f（95%% CI %.2f–%.2f）；F 检验 p=%.3f；Brown-Forsythe p=%.3f'
          % (ratio, lo, hi, 2 * min(stats.f.cdf(ratio, 7, 7), stats.f.sf(ratio, 7, 7)),
             stats.levene(I[m], O[m], center='median').pvalue))
    print('  初始化组内各值: ' + ' '.join('%.4f' % v for v in I[m]))
    print('  顺序组内各值:   ' + ' '.join('%.4f' % v for v in O[m]))
