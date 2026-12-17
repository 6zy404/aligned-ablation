"""S 实验分析（2026-09-18）：换打乱种子重新训练随机图对照，核心结论「真实图 − 随机图」是否依赖打乱种子 42。
先核对：每个结果文件 universe 正确、n_epoch=25 且跑满、graph_mode=gat、shuffle_seed 为 1 / 2、种子 0–15 齐全。
比较（按训练种子配对，n=16）：真实图 − 随机图（打乱种子 42 / 1 / 2 / 三者平均）；随机图之间（1−42、2−42、2−1）；各随机图 − MASTER。
用法：python analyze_S.py csi800（或 csi300；结果须已下载到 backup_server/results_S800 / results_S300）。输出追加到 analyze_S_output.txt。"""
import sys, numpy as np, pandas as pd
from scipy import stats

U = sys.argv[1]; assert U in ('csi300', 'csi800')
R = 'backup_server'
RB = {'csi300': 'results_B', 'csi800': 'results_B800'}[U]
RS = 'results_S' + U[3:]
out = open('analyze_S_output.txt', 'a', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

say('\n===== %s =====' % U)
bad = []
def load(d, tag, shuf):
    v = []
    for s in range(16):
        r = pd.read_csv('%s/%s/%s_%d.csv' % (R, d, tag, s)).iloc[0]
        if shuf is not None:
            ok = (r.universe == U and int(r.n_epoch) == 25 and int(r.stopped_at_epoch) in (24, 25) and r.graph_mode == 'gat'
                  and int(r.shuffle_seed) == shuf and int(r.seed) == s)
            if not ok: bad.append('%s seed %d' % (tag, s))
        v.append(float(r.RankIC))
    return np.array(v)
G = {'real': load(RB, 'graph_gat', None), 'r42': load(RB, 'graph_gat_rand', None),
     'r1': load(RS, 'graph_gat_rand1', 1), 'r2': load(RS, 'graph_gat_rand2', 2),
     'base': load('results_' + U, 'base', None)}
say('核对：' + ('全部通过（32 个新结果：%s，25 轮，gat，打乱种子 1/2，种子 0–15）' % U if not bad else '**不符：%s**' % bad))
if bad: sys.exit(1)
stp = sorted(set(int(pd.read_csv('%s/%s/graph_gat_rand1_%d.csv' % (R, RS, s)).stopped_at_epoch.iloc[0]) for s in range(16)))
say('  stopped_at_epoch 取值：%s' % stp)
G['rmean'] = (G['r42'] + G['r1'] + G['r2']) / 3

say('均值（SD）：' + '，'.join('%s %.5f（%.5f）' % (k, G[k].mean(), G[k].std(ddof=1)) for k in ('real', 'r42', 'r1', 'r2', 'base')))
def cmp(a, b, name):
    d = G[a] - G[b]; n = len(d); m, s = d.mean(), d.std(ddof=1)
    ci = stats.t.interval(0.95, n - 1, loc=m, scale=s / np.sqrt(n))
    say('  %-22s %+.5f  SD %.5f  >0 %2d/16  t p=%-8.2g Wilcoxon p=%-8.2g 95%%CI [%+.5f, %+.5f]  dz %.2f  同种子相关 %.3f' % (
        name, m, s, (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue, ci[0], ci[1], m / s,
        np.corrcoef(G[a], G[b])[0, 1]))
say('真实图 − 随机图：')
for k, nm in (('r42', '打乱种子 42（原）'), ('r1', '打乱种子 1（新）'), ('r2', '打乱种子 2（新）'), ('rmean', '三个随机图平均')):
    cmp('real', k, nm)
say('随机图之间（打乱种子的影响）：')
for a, b in (('r1', 'r42'), ('r2', 'r42'), ('r2', 'r1')):
    cmp(a, b, '%s − %s' % (a, b))
say('随机图 − MASTER：')
for k in ('r42', 'r1', 'r2'):
    cmp(k, 'base', '%s − MASTER' % k)
S3 = np.vstack([G['r42'], G['r1'], G['r2']])
say('三个随机图在同一训练种子上的 SD 平均 %.5f；训练种子之间的 SD（随机图平均）%.5f' % (S3.std(axis=0, ddof=1).mean(), G['rmean'].std(ddof=1)))
pd.DataFrame({k: v for k, v in G.items()}).rename_axis('seed').to_csv('analyze_S_%s.csv' % U)
