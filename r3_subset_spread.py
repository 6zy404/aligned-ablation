"""图 3（子集分布图）的分布数字：负值比例、5/25/50/75/95 分位与四分位距（2026-10-11；台账 #37、#47(d)）。
目的：paper_figs.py 画图 3 时算这些分位但不全打印；本脚本独立于 paper_figs.py 重写（不导入它），
从结果文件出发，穷举 16 个种子中全部 n 个的子集（n=3、5、8），给出子集均值分布的各项数字，
既作 #47(d) 四分位距的出处，也作 paper_figs.py 中 #37 核对值的独立复算。
输入：
  - 611 天：w611/backup_server/results_{csi300,csi800}/base_*.csv，results_B / results_B800 的 graph_gat_*、graph_gat_rand_*（各 16 个种子）；
  - 619 天（只给 SWA 面板）：backup_server/results_B/base_swa_*.csv（swa_RankIC）与 backup_server/results_csi300/base_*.csv。
窗口：图模型 − MASTER、真实图 − 打乱图为 611 天；SWA − 最终权重为 619 天（SWA 平均权重未保存，台账 #24）。
分位用 numpy.percentile 的默认线性插值（与 paper_figs.py 相同）。
输出：r3_out/subset_spread_output.txt、r3_out/subset_spread.csv。
用法：在 MASTER/ 下 python r3_subset_spread.py"""
import itertools, os
import numpy as np, pandas as pd

W = os.path.join('w611', 'backup_server')
O = 'backup_server'
rd = lambda p: float(pd.read_csv(p).RankIC.iloc[0])
S = range(16)
D = {}
for u, rb in (('csi300', 'results_B'), ('csi800', 'results_B800')):
    base = np.array([rd('%s/results_%s/base_%d.csv' % (W, u, s)) for s in S])
    gat = np.array([rd('%s/%s/graph_gat_%d.csv' % (W, rb, s)) for s in S])
    rnd = np.array([rd('%s/%s/graph_gat_rand_%d.csv' % (W, rb, s)) for s in S])
    D[('图模型 − MASTER（普通比较）', u, '611')] = gat - base
    D[('真实图 − 打乱图（匹配对照）', u, '611')] = gat - rnd
swa = np.array([float(pd.read_csv('%s/results_B/base_swa_%d.csv' % (O, s)).swa_RankIC.iloc[0]) for s in S])
base619 = np.array([rd('%s/results_csi300/base_%d.csv' % (O, s)) for s in S])
D[('SWA − 最终权重', 'csi300', '619')] = swa - base619

out = open('r3_out/subset_spread_output.txt', 'w', encoding='utf-8')
def say(s):
    print(s); out.write(s + '\n')

say('图 3 子集分布：16 个种子中全部 n 个的子集，子集均值的分布（n=3：560 个；n=5：4368 个；n=8：12870 个）')
rows = []
for (name, u, win), d in D.items():
    say('\n%s，%s，%s 天；全部 16 个种子均值 %+.5f' % (name, u, win, d.mean()))
    for n in (3, 5, 8):
        v = np.array([d[list(c)].mean() for c in itertools.combinations(S, n)])
        p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        neg = (v < 0).mean()
        say('  n=%d：子集 %5d 个，为负 %.1f%%（%.4f）｜5%% %+.5f  25%% %+.5f  中位 %+.5f  75%% %+.5f  95%% %+.5f｜四分位距 %.5f｜子集均值的均值 %+.5f' % (
            n, len(v), 100 * neg, neg, p5, p25, p50, p75, p95, p75 - p25, v.mean()))
        assert abs(v.mean() - d.mean()) < 1e-12, '子集均值的均值应等于全样本均值'
        rows.append(dict(contrast=name, universe=u, window=win, n=n, subsets=len(v), neg_share=neg,
                         p5=p5, p25=p25, p50=p50, p75=p75, p95=p95, iqr=p75 - p25))
pd.DataFrame(rows).to_csv('r3_out/subset_spread.csv', index=False)
say('\n（四分位距 = 75% 分位 − 25% 分位；图 3 粗线即这一段，细线为 5%–95%）')
out.close()
