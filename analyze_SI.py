"""SI 实验分析（共享初始化，2026-09-19）：行业图模型与同种子原版 MASTER 共享主干初值、随机数流、数据顺序后，
「行业图 − MASTER」这一直接比较是否变得可检验。
先核对：32 个新结果 universe 正确、25 轮跑满、graph_mode=gat、shuffle_seed（真实图空 / 随机图 42）、种子 0–15 齐全。
比较（按种子配对，n=16）：
  共享：真实图_si − MASTER、随机图_si − MASTER、真实图_si − 随机图_si
  不共享（已有，对照）：真实图 − MASTER、随机图 − MASTER、真实图 − 随机图
  两种真实图之间：真实图_si − 真实图（初始化方式本身的影响）
另给：各比较的同种子相关、差值 SD，以及按实测效应（精确非中心 t，α=0.05 双侧，功效 80%）所需种子数。
用法：python analyze_SI.py csi800（或 csi300）。输出追加到 analyze_SI_output.txt，数据写 analyze_SI_{universe}.csv。"""
import sys, numpy as np, pandas as pd
from scipy import stats

U = sys.argv[1]; assert U in ('csi300', 'csi800')
R = 'backup_server'
RB = {'csi300': 'results_B', 'csi800': 'results_B800'}[U]
RS = 'results_SI' + U[3:]
out = open('analyze_SI_output.txt', 'a', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

say('\n===== %s =====' % U)
bad = []
def load(d, tag, shuf='skip'):
    v = []
    for s in range(16):
        r = pd.read_csv('%s/%s/%s_%d.csv' % (R, d, tag, s)).iloc[0]
        if shuf != 'skip':
            ss = '' if pd.isna(r.shuffle_seed) else str(int(r.shuffle_seed))
            if not (r.universe == U and int(r.n_epoch) == 25 and int(r.stopped_at_epoch) == 24 and r.graph_mode == 'gat'
                    and ss == shuf and int(r.seed) == s):
                bad.append('%s seed %d' % (tag, s))
        v.append(float(r.RankIC))
    return np.array(v)
G = {'base': load('results_' + U, 'base'), 'real': load(RB, 'graph_gat'), 'rand': load(RB, 'graph_gat_rand'),
     'real_si': load(RS, 'graph_gat_si', ''), 'rand_si': load(RS, 'graph_gat_rand_si', '42')}
say('核对：' + ('全部通过（32 个新结果：%s，25 轮，gat，真实图 / 打乱种子 42，种子 0–15）' % U if not bad else '**不符：%s**' % bad))
if bad: sys.exit(1)
say('均值（SD）：' + '，'.join('%s %.5f（%.5f）' % (k, v.mean(), v.std(ddof=1)) for k, v in G.items()))

def _pow2(tc, df, nc):
    """双侧功效 P(T>tc)+P(T<−tc)，T ~ 非中心 t(df, nc)。与 paper_tables.py 相同。
    2026-10-10：scipy 1.17.1 的 nct.cdf(−tc, df, nc) 在 nc 较大（约 ≥7.5）时返回 nan，原写法把 nan 当成「未达 80%」
    跳过该 n。nan 时左尾改用等价式 nct.sf(tc, df, −nc)，并核对 nc>3、取值在 [0, Φ(−nc)] 内；非 nan 时与原写法逐位相同。"""
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)
    assert not np.isnan(up), ('nct 右尾 nan', tc, df, nc)
    if np.isnan(lo):
        lo = stats.nct.sf(tc, df, -nc)
        assert nc > 3 and 0 <= lo <= stats.norm.cdf(-nc) * (1 + 1e-9), ('nct 左尾 nan 且替代值不可信', tc, df, nc, lo)
    return up + lo
def seeds_needed(delta, sd):
    prev = 0.0
    for n in range(2, 5000):
        df, nc = n - 1, delta / sd * np.sqrt(n)
        tc = stats.t.ppf(0.975, df)
        p = _pow2(tc, df, nc)   # 2026-10-10：nan 安全；并核对功效随 n 单调不减
        assert p >= prev - 1e-12, ('功效随 n 下降', delta, sd, n, prev, p)
        if p >= 0.8: return n
        prev = p
    return None
def cmp(a, b, name):
    d = G[a] - G[b]; n = len(d); m, s = d.mean(), d.std(ddof=1)
    ci = stats.t.interval(0.95, n - 1, loc=m, scale=s / np.sqrt(n))
    need = seeds_needed(abs(m), s) if m != 0 else None
    say('  %-26s %+.5f  SD %.5f  >0 %2d/16  t p=%-8.2g Wilcoxon p=%-8.2g 95%%CI [%+.5f, %+.5f]  dz %+.2f  相关 %+.3f  按实测效应需 %s 个种子' % (
        name, m, s, (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue, ci[0], ci[1], m / s,
        np.corrcoef(G[a], G[b])[0, 1], need))
say('共享初始化（新）：')
cmp('real_si', 'base', '真实图_si − MASTER')
cmp('rand_si', 'base', '随机图_si − MASTER')
cmp('real_si', 'rand_si', '真实图_si − 随机图_si')
say('不共享（已有，对照）：')
cmp('real', 'base', '真实图 − MASTER')
cmp('rand', 'base', '随机图 − MASTER')
cmp('real', 'rand', '真实图 − 随机图')
say('初始化方式本身：')
cmp('real_si', 'real', '真实图_si − 真实图')
cmp('rand_si', 'rand', '随机图_si − 随机图')
pd.DataFrame(G).rename_axis('seed').to_csv('analyze_SI_%s.csv' % U)
