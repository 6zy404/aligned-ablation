"""E 实验分析（纯容量模块，2026-09-22；2026-09-23 加入 CSI800）：共享初始化这一比较设计在「非图」的改动上是否同样有效，
以及单纯增加容量本身有没有用。先核对 32 个结果文件（csi300、25 轮跑满、种子 0–15）。
比较（按种子配对，n=16）：纯容量_si − MASTER、纯容量 − MASTER（不对齐）、两者之间；
并与行业图的两组（真实图_si − MASTER、真实图 − MASTER）并列，看差值 SD 与所需种子数的变化倍数。
用法：python analyze_E.py [csi300|csi800]（默认 csi300）。输出 analyze_E_output.txt（追加）、analyze_E_{universe}.csv。"""
import sys, numpy as np, pandas as pd
from scipy import stats
R = 'backup_server'
U = sys.argv[1] if len(sys.argv) > 1 else 'csi300'
assert U in ('csi300', 'csi800')
RB = {'csi300': 'results_B', 'csi800': 'results_B800'}[U]
E, SI = 'results_E' + U[3:], 'results_SI' + U[3:]
out = open('analyze_E_output.txt', 'a', encoding='utf-8')
say0 = lambda: None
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
G = dict(base=load('results_' + U, 'base', False), ffn_si=load(E, 'base_ffn_si'),
         ffn=load(E, 'base_ffn'), graph_si=load(SI, 'graph_gat_si', False),
         graph=load(RB, 'graph_gat', False))
say('核对通过：32 个新结果（%s，25 轮，种子 0–15）' % U)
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
def need(delta, sd):
    prev = 0.0
    for n in range(2, 5000):
        df, nc = n - 1, delta / sd * np.sqrt(n); tc = stats.t.ppf(0.975, df)
        p = _pow2(tc, df, nc)   # 2026-10-10：nan 安全；并核对功效随 n 单调不减
        assert p >= prev - 1e-12, ('功效随 n 下降', delta, sd, n, prev, p)
        if p >= 0.8: return n
        prev = p
rows = []
def cmp(a, b, nm):
    d = G[a] - G[b]; m, s = d.mean(), d.std(ddof=1)
    ci = stats.t.interval(0.95, 15, loc=m, scale=s / 4)
    n_ = need(abs(m), s) if m != 0 else None
    say('  %-26s %+.5f  SD %.5f  >0 %2d/16  t p=%-9.2g 95%%CI [%+.5f, %+.5f]  相关 %+.3f  按实测效应需 %s 个种子' % (
        nm, m, s, (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, ci[0], ci[1], np.corrcoef(G[a], G[b])[0, 1], n_))
    rows.append(dict(cmp=nm, mean=m, sd=s, pos=int((d > 0).sum()), p=stats.ttest_1samp(d, 0).pvalue,
                     corr=np.corrcoef(G[a], G[b])[0, 1], seeds=n_))
say('\n纯容量模块（本次新增）：')
cmp('ffn_si', 'base', '纯容量_si − MASTER（对齐）')
cmp('ffn', 'base', '纯容量 − MASTER（不对齐）')
cmp('ffn_si', 'ffn', '纯容量_si − 纯容量')
say('\n行业图（已有，作对照）：')
cmp('graph_si', 'base', '真实图_si − MASTER（对齐）')
cmp('graph', 'base', '真实图 − MASTER（不对齐）')
r = pd.DataFrame(rows).set_index('cmp')
say('\n对齐带来的变化（差值 SD 倍数 / 所需种子数倍数）：')
for a, b, nm in (('纯容量_si − MASTER（对齐）', '纯容量 − MASTER（不对齐）', '纯容量模块'),
                 ('真实图_si − MASTER（对齐）', '真实图 − MASTER（不对齐）', '行业图')):
    say('  %-8s 差值 SD %.5f → %.5f（降为 1/%.1f）；同种子相关 %+.3f → %+.3f；所需种子 %s → %s' % (
        nm, r.loc[b, 'sd'], r.loc[a, 'sd'], r.loc[b, 'sd'] / r.loc[a, 'sd'], r.loc[b, 'corr'], r.loc[a, 'corr'],
        r.loc[b, 'seeds'], r.loc[a, 'seeds']))
pd.DataFrame(G).rename_axis('seed').to_csv('analyze_E_%s.csv' % U)
out.close()
