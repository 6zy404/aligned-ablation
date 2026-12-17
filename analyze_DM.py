"""行业内去均值输入（base_dm）分析（2026-09-29，第二份审阅意见 3.6）。架构与原版相同、随机数消耗相同 → 与 base 同种子天然配对。
比较（按种子配对，n=16）：
  去均值 − MASTER            行业内去均值这种常见用法值多少
  真实图_si − 去均值          图分支在去均值之上还多值多少
  去均值 − 行业指示_si        两种"不读邻居状态"的用法之间
用法：python analyze_DM.py [csi300|csi800]。输出 analyze_DM_output.txt（追加）、analyze_DM_{universe}.csv。"""
import sys, numpy as np, pandas as pd
from scipy import stats
R = 'backup_server'
U = sys.argv[1] if len(sys.argv) > 1 else 'csi300'
assert U in ('csi300', 'csi800')
sfx = U[3:]
out = open('analyze_DM_output.txt', 'a', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
def load(d, tag, chk=True):
    v = []
    for s in range(16):
        r = pd.read_csv('%s/%s/%s_%d.csv' % (R, d, tag, s)).iloc[0]
        if chk: assert r.universe == U and int(r.n_epoch) == 25 and int(r.stopped_at_epoch) == 24 and int(r.seed) == s, (tag, s)
        v.append(float(r.RankIC))
    return np.array(v)
say(chr(10) + '==================== %s ====================' % U)
G = dict(base=load('results_' + U, 'base', False), dm=load('results_D' + sfx, 'base_dm'),
         graph_si=load('results_SI' + sfx, 'graph_gat_si', False), ind_si=load('results_X' + sfx, 'base_ind_si', False))
say('核对通过：16 个新结果（%s，25 轮，种子 0–15）' % U)
say('均值（SD）：' + '，'.join('%s %.5f（%.5f）' % (k, v.mean(), v.std(ddof=1)) for k, v in G.items()))
rows = []
def cmp(a, b, nm):
    d = G[a] - G[b]; m, s = d.mean(), d.std(ddof=1)
    ci = stats.t.interval(0.95, 15, loc=m, scale=s / 4)
    say('  %-24s %+.5f  SD %.5f  >0 %2d/16  t p=%-9.2g Wilcoxon p=%-8.2g 95%%CI [%+.5f, %+.5f]  相关 %+.3f' % (
        nm, m, s, (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue, ci[0], ci[1], np.corrcoef(G[a], G[b])[0, 1]))
    rows.append(dict(cmp=nm, mean=m, sd=s, pos=int((d > 0).sum()), p=stats.ttest_1samp(d, 0).pvalue, pw=stats.wilcoxon(d).pvalue,
                     lo=ci[0], hi=ci[1], corr=np.corrcoef(G[a], G[b])[0, 1]))
cmp('dm', 'base', '去均值 − MASTER')
cmp('graph_si', 'dm', '真实图_si − 去均值')
cmp('dm', 'ind_si', '去均值 − 行业指示_si')
pd.DataFrame(rows).to_csv('analyze_DM_%s_cmp.csv' % U, index=False)
pd.DataFrame(G).rename_axis('seed').to_csv('analyze_DM_%s.csv' % U)
out.close()
