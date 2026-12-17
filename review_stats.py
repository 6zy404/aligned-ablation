"""回应审阅意见（2026-09-17）：
  (a) 两个股票池分别报告配对检验：t、Wilcoxon、符号检验、95% CI、效应量 dz；合并前先检验两池效应是否相同。
  (b) 图一的「前 n 个种子」是否有排序偏差：从 16 个种子中随机抽 n 个（不放回，重复 20000 次），看子集均值的分布。
只读 backup_server/ 的结果文件，输出 review_stats_output.txt 同内容到屏幕。
2026-10-11（主口径改为 611 天）：除 SWA 外一律读当前目录的 backup_server/（在 w611/ 中运行即 611 天：
  cd w611 && PYTHONIOENCODING=utf-8 python ../review_stats.py，写 w611/review_subsample.csv）。
  SWA 平均权重从未保存，没有 611 天版本（台账 #24），所以 SWA 两行固定读脚本所在目录（MASTER/）下的原始 619 天文件
  backup_server/results_B/base_swa_* 与 backup_server/results_csi300/base_*，标签注明「619 天」，不得与 611 天数字混用。
  合并符号检验原写死 binomtest(32, 32)，改为按实际为正的个数计算。在 MASTER/ 下运行时数值不变（仅 SWA 标签多了「619 天」）。"""
import itertools, os, numpy as np, pandas as pd
from scipy import stats

R = 'backup_server'
R619 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backup_server')   # 2026-10-11：SWA 只读原始 619 天文件
rd = lambda p: float(pd.read_csv(p).RankIC.iloc[0])
try:   # 2026-10-11：带 dates 键的 ens_compare_preds.npz 只存在于 w611/ 镜像 → 611 天口径（同 ens_fix.py 的判定）
    with np.load('ens_compare_preds.npz') as _z:
        W611 = 'dates' in _z.files
        if W611:
            assert len(_z['dates']) == 611 and str(_z['dates'][0]) == '2020-07-01', 'w611 镜像日期不是 611 天 / 2020-07-01 起'
except FileNotFoundError:
    W611 = False
print('主口径：%s（当前目录 %s）；SWA 两行：619 天原始文件（%s）' % ('611 天' if W611 else '619 天', os.getcwd(), R619))
SWA = 'SWA-最终权重(619天)'   # 2026-10-11：标签注明窗口
U = {}
for u, rb in (('csi300', 'results_B'), ('csi800', 'results_B800')):
    base = np.array([rd('%s/results_%s/base_%d.csv' % (R, u, s)) for s in range(16)])
    gat = np.array([rd('%s/%s/graph_gat_%d.csv' % (R, rb, s)) for s in range(16)])
    rnd = np.array([rd('%s/%s/graph_gat_rand_%d.csv' % (R, rb, s)) for s in range(16)])
    U[u] = {'真实图-随机图': gat - rnd, '真实图-MASTER': gat - base, '随机图-MASTER': rnd - base}
swa = np.array([float(pd.read_csv('%s/results_B/base_swa_%d.csv' % (R619, s)).swa_RankIC.iloc[0]) for s in range(16)])
base300 = np.array([rd('%s/results_csi300/base_%d.csv' % (R619, s)) for s in range(16)])   # 2026-10-11：619 天基线，与 SWA 同窗口
U['csi300'][SWA] = swa - base300

print('=== (a) 分池配对检验（n=16，双侧）===')
print('%-7s %-14s %9s %8s %6s %9s %9s %9s %21s %6s' % ('股票池', '比较', '均值', 'SD', '>0', 't p', 'Wilcoxon', '符号 p', '95% CI', 'dz'))
for u in U:
    for k, d in U[u].items():
        n = len(d); m, s = d.mean(), d.std(ddof=1)
        ci = stats.t.interval(0.95, n - 1, loc=m, scale=s / np.sqrt(n))
        pos = int((d > 0).sum())
        print('%-7s %-14s %+9.5f %8.5f %3d/16 %9.2g %9.2g %9.2g  [%+.5f, %+.5f] %6.2f' % (
            u, k, m, s, pos, stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue,
            stats.binomtest(pos, n).pvalue, ci[0], ci[1], m / s))

print('\n=== 两池能否合并（真实图-随机图）===')
a, b = U['csi300']['真实图-随机图'], U['csi800']['真实图-随机图']
print('均值差 %+.5f，Welch p=%.2f；SD 比 %.2f，Levene(Brown-Forsythe) p=%.2f' % (
    a.mean() - b.mean(), stats.ttest_ind(a, b, equal_var=False).pvalue, a.std(ddof=1) / b.std(ddof=1),
    stats.levene(a, b, center='median').pvalue))
c = np.concatenate([a, b])
cpos = int((c > 0).sum())   # 2026-10-11：原写死 binomtest(32, 32)，改为实际为正的个数
print('合并 %d 个：均值 %+.5f，t p=%.2g，符号检验 p=%.2g（%d/%d）' % (len(c), c.mean(), stats.ttest_1samp(c, 0).pvalue,
                                                     stats.binomtest(cpos, len(c)).pvalue, cpos, len(c)))
# 两池各自独立，Fisher 合并 p
print('Fisher 合并两池 t 检验 p=%.2g' % stats.combine_pvalues([stats.ttest_1samp(a, 0).pvalue, stats.ttest_1samp(b, 0).pvalue]).pvalue)

print('\n=== (b) 前 n 个 vs 随机 n 个子集（CSI300 为主，CSI800 附后）===')
rng = np.random.default_rng(0)
CASES = [('csi300', '真实图-MASTER'), ('csi300', SWA), ('csi300', '真实图-随机图'),
         ('csi800', '真实图-MASTER'), ('csi800', '真实图-随机图')]
rows = []
for u, k in CASES:
    d = U[u][k]
    print('%s %s（16 个全用 %+.5f；前 n 个均值在随机子集分布中的分位）' % (u, k, d.mean()))
    for n in (3, 5, 8):
        sub = np.array([d[list(c)].mean() for c in itertools.combinations(range(16), n)])  # 穷举全部子集
        q = (sub < d[:n].mean()).mean()
        print('  n=%2d 前 n 个 %+.5f | 随机子集 均值 %+.5f，中位 %+.5f，5%%–95%% [%+.5f, %+.5f]，<0 占 %4.1f%%，分位 %3.0f%%' % (
            n, d[:n].mean(), sub.mean(), np.median(sub), *np.percentile(sub, [5, 95]), 100 * (sub < 0).mean(), 100 * q))
        rows.append(dict(universe=u, comparison=k, n=n, first_n=d[:n].mean(), sub_mean=sub.mean(),
                         p5=np.percentile(sub, 5), p25=np.percentile(sub, 25), p50=np.median(sub),
                         p75=np.percentile(sub, 75), p95=np.percentile(sub, 95), neg_share=(sub < 0).mean(), first_n_quantile=q))
    rows.append(dict(universe=u, comparison=k, n=16, first_n=d.mean(), sub_mean=d.mean(), p5=d.mean(), p25=d.mean(),
                     p50=d.mean(), p75=d.mean(), p95=d.mean(), neg_share=float(d.mean() < 0), first_n_quantile=np.nan))
pd.DataFrame(rows).to_csv('review_subsample.csv', index=False)
print('\n写入 review_subsample.csv')
