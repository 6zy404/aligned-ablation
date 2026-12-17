import pandas as pd, numpy as np
from scipy import stats
df = pd.read_csv('experiments.csv'); df = df[df.n_epoch == 40]

d = df[df.tag == 'base_swa'].copy().sort_values('seed')
d['swa_RankIC'] = pd.to_numeric(d['swa_RankIC'], errors='coerce')
d['swa_IC'] = pd.to_numeric(d['swa_IC'], errors='coerce')
swa = (d['swa_RankIC'] - d['RankIC']).values
p = df.pivot_table(index='seed', columns='tag', values='RankIC')
gat = (p['graph_gat'] - p['base']).dropna().values

print('=== Colas 第 4 条:小样本会低估标准差 ===')
print('%-8s %-10s %-10s %-10s' % ('', 'n 小时', 'n=16 时', '低估了'))
for name, arr, n0 in [('SWA', swa, 3), ('GAT', gat, 5)]:
    s0, s1 = arr[:n0].std(ddof=1), arr.std(ddof=1)
    print('%-8s %-10.5f %-10.5f %.0f%%' % (name + ' 标准差', s0, s1, (1 - s0/s1) * 100))
print()
for name, arr, n0 in [('SWA', swa, 3), ('GAT', gat, 5)]:
    m0, s0 = arr[:n0].mean(), arr[:n0].std(ddof=1)
    m1, s1 = arr.mean(), arr.std(ddof=1)
    need0 = next((n for n in range(3,500) if 1-stats.t.cdf(stats.t.ppf(0.975,n-1)-(m0/(s0/np.sqrt(n))),n-1)>=0.8), None)
    need1 = next((n for n in range(3,500) if 1-stats.t.cdf(stats.t.ppf(0.975,n-1)-(m1/(s1/np.sqrt(n))),n-1)>=0.8), None)
    print('%s: n=%d 时功效分析说"需 %s 个种子"; 用 n=16 的真实估计则需 %s 个'
          % (name, n0, need0, need1))

print()
print('=== Colas 第 3 条:多重比较未校正 ===')
t_r, p_r = stats.ttest_rel(d['swa_RankIC'], d['RankIC'])
t_i, p_i = stats.ttest_rel(d['swa_IC'], d['IC'])
print('  SWA 的 RankIC: p=%.4f' % p_r)
print('  SWA 的 IC    : p=%.4f  <- 我之前说"勉强显著"' % p_i)
print('  同时检验 2 个指标,Bonferroni 校正后阈值 α=0.025')
print('  -> IC 的 p=%.4f %s 0.025,所以 %s' % (p_i, '<' if p_i < 0.025 else '>',
      '仍然显著' if p_i < 0.025 else '**不显著**'))
