import pandas as pd, numpy as np
from scipy import stats
df = pd.read_csv('experiments.csv')
d = df[(df.tag=='base_swa')&(df.n_epoch==40)].copy().sort_values('seed')
for c in ['swa_IC','swa_RankIC']: d[c]=pd.to_numeric(d[c],errors='coerce')
diff = (d['swa_RankIC']-d['RankIC']).values
print('n = %d 个种子\n'%len(d))
print('%-6s %-10s %-10s %-9s'%('seed','最终权重','SWA','差'))
for _,r in d.iterrows():
    print('%-6d %-10.5f %-10.5f %+.5f'%(r['seed'],r['RankIC'],r['swa_RankIC'],r['swa_RankIC']-r['RankIC']))
m,s = diff.mean(), diff.std(ddof=1)
t,p = stats.ttest_rel(d['swa_RankIC'], d['RankIC'])
lo,hi = stats.t.interval(0.95,len(diff)-1,loc=m,scale=s/np.sqrt(len(diff)))
w = stats.wilcoxon(d['swa_RankIC'], d['RankIC']).pvalue
print()
print('RankIC 均值提升 %+.5f   标准差 %.5f   效应量 d=%.2f'%(m,s,m/s))
print('更优 %d/%d'%((diff>0).sum(),len(diff)))
print('配对 t 检验 p=%.6f    Wilcoxon p=%.6f'%(p,w))
print('95%%CI [%+.5f, %+.5f]  %s'%(lo,hi,'**不含 0**' if lo>0 else '跨过 0'))
print()
di = (d['swa_IC']-d['IC'])
print('IC 均值提升 %+.5f  (配对 t p=%.6f)'%(di.mean(), stats.ttest_rel(d['swa_IC'],d['IC']).pvalue))
print()
print('=== 效应随样本量的变化(与 GAT 对照) ===')
for n in [3,5,8,12,16]:
    if n<=len(diff): print('  SWA  n=%-3d 均值 %+.5f'%(n,diff[:n].mean()))
p2 = df[df.n_epoch==40].pivot_table(index='seed',columns='tag',values='RankIC')
g = (p2['graph_gat']-p2['base']).dropna().values
print()
for n in [5,10,16]:
    if n<=len(g): print('  GAT  n=%-3d 均值 %+.5f'%(n,g[:n].mean()))
print()
print('集成(16 模型,推理成本 16 倍) +0.00723;  SWA 占 %.0f%%,推理成本不变'%(m/0.00723*100))
