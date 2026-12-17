"""X 实验分析（2026-09-24，审稿意见 #3 #7）：两组新对照，均为对齐设计，16 个种子。
  base_ind_si          行业指示变量分支（最便宜的行业信息注入，不用图）
  graph_gat_fixed_si   固定随机分组的图（每天行业规模与真图相同、成员在成分股不变时固定）
先核对 32 个结果文件（25 轮跑满、种子 0–15、股票池正确）。比较（按种子配对，n=16；所有对齐组共享同一份基线初值）：
  行业指示_si − MASTER      行业信息以最便宜的方式注入值多少
  真实图_si − 行业指示_si    图注意力在行业指示之上还多值多少（回答“需不需要图”）
  固定分组_si − MASTER      任何稳定的分组本身值多少
  真实图_si − 固定分组_si    行业内容在稳定分组之上还多值多少
  固定分组_si − 打乱图_si    分组稳定性本身值多少（两者都不含行业内容）
用法：python analyze_X.py [csi300|csi800]。输出 analyze_X_output.txt（追加）、analyze_X_{universe}.csv。"""
import sys, numpy as np, pandas as pd
from scipy import stats
R = 'backup_server'
U = sys.argv[1] if len(sys.argv) > 1 else 'csi300'
assert U in ('csi300', 'csi800')
X, SI = 'results_X' + U[3:], 'results_SI' + U[3:]
out = open('analyze_X_output.txt', 'a', encoding='utf-8')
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
G = dict(base=load('results_' + U, 'base', False), ind_si=load(X, 'base_ind_si'), fixed_si=load(X, 'graph_gat_fixed_si'),
         graph_si=load(SI, 'graph_gat_si', False), rand_si=load(SI, 'graph_gat_rand_si', False))
say('核对通过：32 个新结果（%s，25 轮，种子 0–15）' % U)
say('均值（SD）：' + '，'.join('%s %.5f（%.5f）' % (k, v.mean(), v.std(ddof=1)) for k, v in G.items()))
rows = []
def cmp(a, b, nm):
    d = G[a] - G[b]; m, s = d.mean(), d.std(ddof=1)
    ci = stats.t.interval(0.95, 15, loc=m, scale=s / 4)
    say('  %-28s %+.5f  SD %.5f  >0 %2d/16  t p=%-9.2g Wilcoxon p=%-8.2g 95%%CI [%+.5f, %+.5f]  相关 %+.3f' % (
        nm, m, s, (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue, ci[0], ci[1], np.corrcoef(G[a], G[b])[0, 1]))
    rows.append(dict(cmp=nm, mean=m, sd=s, pos=int((d > 0).sum()), p=stats.ttest_1samp(d, 0).pvalue,
                     pw=stats.wilcoxon(d).pvalue, lo=ci[0], hi=ci[1], corr=np.corrcoef(G[a], G[b])[0, 1]))
say('\n行业信息的便宜注入方式：')
cmp('ind_si', 'base', '行业指示_si − MASTER')
cmp('graph_si', 'ind_si', '真实图_si − 行业指示_si')
say('\n分组稳定性与行业内容：')
cmp('fixed_si', 'base', '固定分组_si − MASTER')
cmp('graph_si', 'fixed_si', '真实图_si − 固定分组_si')
cmp('fixed_si', 'rand_si', '固定分组_si − 打乱图_si')
say('\n已有（作对照）：')
cmp('graph_si', 'base', '真实图_si − MASTER')
cmp('rand_si', 'base', '打乱图_si − MASTER')
pd.DataFrame(rows).to_csv('analyze_X_%s_cmp.csv' % U, index=False)
pd.DataFrame(G).rename_axis('seed').to_csv('analyze_X_%s.csv' % U)
out.close()
