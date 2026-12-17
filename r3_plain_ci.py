# 台账 #80：普通设计 graph_gat − MASTER 与对齐设计 graph_gat_si − MASTER 的配对 95% t 区间与区间宽之比（611 天，n=16）。
# 2026-10-13 由会话草稿 p3_ci.py 原样移入项目（只改这两行注释），供台账 #80 引用；用法：cd w611 && python ../r3_plain_ci.py
import os, sys
import numpy as np, pandas as pd
from scipy import stats
sys.stdout.reconfigure(encoding='utf-8')
BS = 'backup_server'
d0 = pd.read_csv(BS + '/daily_ic/csi300_base.csv'); d0 = d0[d0.seed == 0]
assert len(d0) == 611 and str(d0.date.iloc[0]) == '2020-07-01', (len(d0), d0.date.iloc[0])
RK = lambda d, t: np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (BS, d, t, s)).RankIC.iloc[0]) for s in range(16)])
for U, rb, rs in (('csi300', 'results_B', 'results_SI300'), ('csi800', 'results_B800', 'results_SI800')):
    b = RK('results_' + U, 'base')
    for name, x in (('plain  ', RK(rb, 'graph_gat') - b), ('aligned', RK(rs, 'graph_gat_si') - b)):
        m, sd = x.mean(), x.std(ddof=1)
        hw = stats.t.ppf(0.975, 15) * sd / 4
        p = 2 * stats.t.sf(abs(m / (sd / 4)), 15)
        print('%s %s mean %+.8f sd %.8f hw %.8f lo %+.8f hi %+.8f width %.8f p %.3g npos %d' % (U, name, m, sd, hw, m - hw, m + hw, 2 * hw, p, (x > 0).sum()))
    pl, al = RK(rb, 'graph_gat') - b, RK(rs, 'graph_gat_si') - b
    print('%s width ratio plain/aligned %.4f  (sd ratio %.4f)' % (U, pl.std(ddof=1) / al.std(ddof=1), pl.std(ddof=1) / al.std(ddof=1)))
