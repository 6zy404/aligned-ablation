import pandas as pd, numpy as np
from scipy import stats
d = pd.read_csv('spectrum_csi300.csv')
T = ['gru158','lstm158','transformer158','gru221','lstm221','transformer221','base']
N = {'base':'MASTER(221)'}
pd.set_option('display.float_format', lambda x: '%.5f' % x)
rows=[]
for t in T:
    v=d[d.tag==t]['RankIC']
    rows.append(dict(配置=N.get(t,t),n=len(v),均值=v.mean(),标准差=v.std(ddof=1),
                     变异系数=v.std(ddof=1)/v.mean(),最小=v.min(),最大=v.max()))
r=pd.DataFrame(rows)
print('=== CSI300 方差谱（新协议：lr=1e-5，固定 25 轮）===')
print(r.to_string(index=False))
sd=r.标准差
print('\n标准差 %.5f–%.5f（%.1f 倍）  均值 %.5f–%.5f（%.1f 倍）'
      %(sd.min(),sd.max(),sd.max()/sd.min(),r.均值.min(),r.均值.max(),r.均值.max()/r.均值.min()))

print('\n=== 输入维度（同架构同种子配对）===')
for a in ['gru','lstm','transformer']:
    x=d[d.tag==a+'158'].set_index('seed')['RankIC']; y=d[d.tag==a+'221'].set_index('seed')['RankIC']
    c=x.index.intersection(y.index); df_=(y[c]-x[c])
    print('  %-12s 221−158 = %+.5f  更优 %d/%d  p=%.2e'%(a,df_.mean(),(df_>0).sum(),len(df_),stats.ttest_rel(y[c],x[c])[1]))

print('\n=== 功效表：检出该幅度提升所需种子数（配对，α=0.05，功效 80%）===')
print('%-16s %-9s %s'%('配置','标准差','Δ=0.002  Δ=0.004  Δ=0.006  Δ=0.010'))
for t in T:
    s=d[d.tag==t]['RankIC'].std(ddof=1); out=[]
    for dd in (0.002,0.004,0.006,0.010):
        n=next((n for n in range(3,3000) if 1-stats.t.cdf(stats.t.ppf(0.975,n-1)-dd/(s/np.sqrt(n)),n-1)>=0.8),None)
        out.append('%7s'%(n or '>3000'))
    print('%-16s %-9.5f %s'%(N.get(t,t),s,'  '.join(out)))
