import pandas as pd, numpy as np
from scipy import stats
df = pd.read_csv('experiments.csv')
df = df[df.n_epoch == 40]
d = {(r['tag'], int(r['seed'])) for _, r in df.iterrows()}
for t in ['base', 'graph_gat', 'graph_gat_rand']:
    print('%-15s 已有种子 %d 个' % (t, sum(1 for a, b in d if a == t)))
print()

p = df.pivot_table(index='seed', columns='tag', values='RankIC')

def report(t, label, n):
    sub = p[[t, 'base']].dropna().head(n)
    diff = (sub[t] - sub['base']).values
    m, s = diff.mean(), diff.std(ddof=1)
    tv, pv = stats.ttest_rel(sub[t], sub['base'])
    lo, hi = stats.t.interval(0.95, len(diff)-1, loc=m, scale=s/np.sqrt(len(diff)))
    w = stats.wilcoxon(sub[t], sub['base']).pvalue if len(diff) >= 6 else float('nan')
    print('%s  (n=%d)' % (label, len(diff)))
    print('  均值差 %+.5f   标准差 %.5f   更优 %d/%d' % (m, s, (diff > 0).sum(), len(diff)))
    print('  95%%CI [%+.5f, %+.5f]  %s' % (lo, hi, '跨过 0' if lo < 0 < hi else '不含 0'))
    print('  配对 t 检验 p=%.4f    Wilcoxon p=%.4f' % (pv, w))
    print('  效应量 d=%.2f' % (m/s))
    print()
    return m, pv, lo, hi

r_gat = report('graph_gat', '=== GAT × 真实行业图 ===', 99)
r_rnd = report('graph_gat_rand', '=== GAT × 随机图(对照) ===', 99)

print('=== 关键对比:真实图 vs 随机图 ===')
common = p[['graph_gat', 'graph_gat_rand', 'base']].dropna()
a = (common['graph_gat'] - common['base'])
b = (common['graph_gat_rand'] - common['base'])
print('  在同样的 %d 个种子上:' % len(common))
print('    真实图提升 %+.5f' % a.mean())
print('    随机图提升 %+.5f' % b.mean())
tv, pv = stats.ttest_rel(a, b)
print('    两者之差 %+.5f   配对 t 检验 p=%.4f' % ((a-b).mean(), pv))
print()
g = df[df.tag == 'graph_gat']['lam']
gr = df[df.tag == 'graph_gat_rand']['lam']
print('  门控值:真实图 %.4f±%.4f (n=%d)   随机图 %.4f±%.4f (n=%d)'
      % (g.mean(), g.std(), len(g), gr.mean(), gr.std(), len(gr)))
