"""论文补实验表（2026-10-13 第九轮；补实验分析计划.md 第 6.2 节）：两个服务器补实验的附录表，从冻结分析脚本的输出生成 LaTeX，不手抄数字。
  paper/table_split.tex     表：实验 4 拆分对齐（MASTER + 行业图 GAT 分支，CSI300）——四个臂与 MASTER 的配对差 SD [卡方 95%]、
                            逐种子相关 r（2×2：初值是否对齐 × 分支 dropout 走全局流还是私有生成器），与 A–D 四个差值方差之比
                            [Pitman–Morgan 95%]、Holm p、种子自助 95%（核对用），参照 plain/full 不进 Holm —— 台账 #81
                            读 r3_out/analyze_split_stats.csv（冻结版 analyze_split.py 的输出）
  paper/table_backbone.tex  表：实验 5 换主干（GRU-221、Transformer-221 加纯容量分支，两池）——不对齐 / 对齐的配对差 SD [卡方 95%]、
                            r、方差比 [PM 95%]、Holm p（四块）、检出 +0.002 所需种子数 —— 台账 #82
                            读 r3_out/backbone_summary.csv 与 r3_out/backbone.csv（冻结版 analyze_backbone.py --root results_BB 的输出）
每个印出的值先与台账 #81 #82 的字符串逐个核对（照 paper_results_tables.py 的做法把台账值写死在下面），不符即停止、不写文件（退出码 1）。
另从逐种子原始值独立重算配对差 SD、r、方差比、Pitman–Morgan p 与 Holm，与分析输出核对（相对差 > 1e-9 即停止）：
  实验 4：新臂读 results_SPLIT300/graph_gat_{init,stream}_si_{s}_daily.csv 的逐日 RIC（取 date ≥ 2020-07-01 的 611 天），
          已有臂读 w611/backup_server/results_csi300/base_{s}.csv、results_B/graph_gat_{s}.csv、results_SI300/graph_gat_si_{s}.csv 的 RankIC；
  实验 5：新臂读 results_BB/results_BB{300,800}/{bb}_{ffn,ffn_si}_{s}.csv 的 RankIC_611（断言 n_days_611 = 611、first_day_611 = 2020-07-01），
          基线读 w611/backup_server/results_{csi300,csi800}/{bb}_{s}.csv 的 RankIC。
窗口：611 天（2020-07-01..2022-12-30），种子 0–15。只读输入，CPU；不读也不改 paper_zh/。
用法（在 MASTER/ 下）：CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python paper_extra_tables.py
输出：paper/table_split.tex、paper/table_backbone.tex；标准输出逐项打印核对结果。"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
# 2026-10-13：输出目录可由第一个参数指定（默认 paper；repro_check.py 用 w611/paper 生成后与 paper/ 逐字节核对）
OUTD = sys.argv[1] if len(sys.argv) > 1 else 'paper'
MINUS = '$-$'
SEEDS = list(range(16))
START = '2020-07-01'
BAD = []


def same(item, what, got, want):
    """印出的字符串与台账字符串必须完全相同。"""
    ok = got == want
    print('  %s %-4s %-46s 印出 %-18s 台账 %s' % ('OK ' if ok else '**不符**', item, what, got, want))
    if not ok:
        BAD.append('%s %s' % (item, what))


def close(item, what, got, want, rel=1e-9):
    """独立重算与分析输出的相对差。"""
    ok = abs(got - want) <= rel * max(abs(want), 1e-300)
    print('  %s %-4s %-46s 重算 %-22.15g 输出 %.15g' % ('OK ' if ok else '**不符**', item, what, got, want))
    if not ok:
        BAD.append('%s %s（重算）' % (item, what))


def f5(x):
    return '%.5f' % x


def k3(x):
    """配对差 SD 以 10^-3 为单位印两位小数（= 台账的五位小数）。"""
    return '%.2f' % (1e3 * x)


def sgn(x, d):
    s = ('%+.' + str(d) + 'f') % x
    return MINUS + s[1:] if s.startswith('-') else s


def p_ledger(p):
    """台账写法：两位有效数字；< 1e-4 写 a.be-k。"""
    if p < 1e-4:
        m, e = ('%.1e' % p).split('e')
        return '%se%d' % (m, int(e))
    return '%#.2g' % p


def p_tex(p):
    if p < 1e-4:
        m, e = ('%.1e' % p).split('e')
        return '$%s\\times10^{%d}$' % (m, int(e))
    return '%#.2g' % p


def pm_p(dx, dy):
    """Pitman–Morgan：var(dx) = var(dy) ⇔ corr(dx+dy, dx−dy) = 0，t 分布 df = n − 2，双侧。"""
    n = len(dx)
    r = np.corrcoef(dx + dy, dx - dy)[0, 1]
    t = r * np.sqrt((n - 2) / (1 - r * r))
    return 2 * stats.t.sf(abs(t), n - 2)


def holm(ps):
    ps = np.asarray(ps, float)
    o = np.argsort(ps)
    adj = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        adj[j] = run
    return adj


# ============================== 实验 4：拆分对齐（台账 #81） ==============================
print('=== 表 split（台账 #81）===')
S = pd.read_csv('r3_out/analyze_split_stats.csv')
assert (S.n == 16).all(), 'analyze_split_stats.csv 的 n 不是 16'
PR = S[S.kind == 'pair'].set_index('x')
RA = S[S.kind == 'ratio'].set_index(['x', 'y'])
assert list(PR.index) == ['plain', 'init', 'stream', 'full'] and set(PR.y) == {'base'}, PR.index

# 独立重算：逐种子 611 天 RankIC
W = 'w611/backup_server'


def rk611_w(d, tag):
    v = []
    for s in SEEDS:
        z = pd.read_csv('%s/%s/%s_%d.csv' % (W, d, tag, s))
        assert int(z.seed.iloc[0]) == s
        v.append(float(z.RankIC.iloc[0]))
    return np.array(v)


def rk611_daily(tag):
    v = []
    for s in SEEDS:
        z = pd.read_csv('results_SPLIT300/%s_%d_daily.csv' % (tag, s))
        assert len(z) == 619 and (z.seed == s).all() and (z.tag == tag).all()
        z = z[z.date >= START]
        assert len(z) == 611 and z.date.iloc[0] == START and z.date.iloc[-1] == '2022-12-30', (tag, s)
        v.append(float(z.RIC.mean()))
    return np.array(v)


A4 = dict(base=rk611_w('results_csi300', 'base'), plain=rk611_w('results_B', 'graph_gat'),
          full=rk611_w('results_SI300', 'graph_gat_si'),
          init=rk611_daily('graph_gat_init_si'), stream=rk611_daily('graph_gat_stream_si'))
D4 = {k: A4[k] - A4['base'] for k in ('plain', 'init', 'stream', 'full')}
for k in D4:
    close('#81', '%s 配对差 SD' % k, D4[k].std(ddof=1), PR.loc[k, 'sd'])
    close('#81', '%s 同种子相关 r' % k, np.corrcoef(A4[k], A4['base'])[0, 1], PR.loc[k, 'r'])
FAM = [('plain', 'init'), ('plain', 'stream'), ('init', 'full'), ('stream', 'full')]
p4 = [pm_p(D4[x], D4[y]) for x, y in FAM]
for (x, y), p, ph in zip(FAM, p4, holm(p4)):
    close('#81', '%s/%s 方差比' % (x, y), D4[x].var(ddof=1) / D4[y].var(ddof=1), RA.loc[(x, y), 'var_ratio'])
    close('#81', '%s/%s PM p' % (x, y), p, RA.loc[(x, y), 'p_pm'])
    close('#81', '%s/%s Holm p' % (x, y), ph, RA.loc[(x, y), 'p_holm'])
close('#81', 'plain/full 方差比（参照）', D4['plain'].var(ddof=1) / D4['full'].var(ddof=1), RA.loc[('plain', 'full'), 'var_ratio'])
close('#81', 'plain/full PM p（参照）', pm_p(D4['plain'], D4['full']), RA.loc[('plain', 'full'), 'p_pm'])

# 台账 #81 的字符串：配对差 SD [卡方 95%]、r
E81P = {'plain': ('0.00719', '0.00531', '0.01113', '-0.285'),
        'init': ('0.00227', '0.00168', '0.00352', '+0.879'),
        'stream': ('0.00660', '0.00487', '0.01021', '-0.201'),
        'full': ('0.00103', '0.00076', '0.00160', '+0.974')}
for k, (sd, lo, hi, r) in E81P.items():
    row = PR.loc[k]
    same('#81', '%s SD' % k, f5(row.sd), sd)
    same('#81', '%s SD 卡方下端' % k, f5(row.sd_lo), lo)
    same('#81', '%s SD 卡方上端' % k, f5(row.sd_hi), hi)
    same('#81', '%s r' % k, '%+.3f' % row.r, r)
    # 表里以 10^-3 为单位印两位小数：与台账五位小数逐位对应
    for v, w in ((row.sd, sd), (row.sd_lo, lo), (row.sd_hi, hi)):
        same('#81', '%s 表中 ×1e3' % k, k3(v), '%.2f' % (1e3 * float(w)))
# 方差比、PM 区间、Holm p、自助区间
E81R = {('plain', 'init'): ('A', '10.00', '3.36', '29.79', '0.00032', '2.62', '32.23'),
        ('plain', 'stream'): ('B', '1.19', '0.98', '1.45', '0.079', '1.06', '1.63'),
        ('init', 'full'): ('C', '4.84', '1.68', '13.97', '0.0091', '1.92', '11.50'),
        ('stream', 'full'): ('D', '40.76', '13.78', '120.53', '5.0e-8', '10.04', '120.71'),
        ('plain', 'full'): ('ref', '48.44', '16.44', '142.72', None, '14.00', '137.12')}
for key, (lab, vr, lo, hi, ph, blo, bhi) in E81R.items():
    row = RA.loc[key]
    same('#81', '%s 方差比' % lab, '%.2f' % row.var_ratio, vr)
    same('#81', '%s PM 下端' % lab, '%.2f' % row.pm_lo, lo)
    same('#81', '%s PM 上端' % lab, '%.2f' % row.pm_hi, hi)
    same('#81', '%s 自助下端' % lab, '%.2f' % row.bs_lo, blo)
    same('#81', '%s 自助上端' % lab, '%.2f' % row.bs_hi, bhi)
    if ph is None:
        assert pd.isna(row.p_holm), '参照比值不应有 Holm p'
    else:
        same('#81', '%s Holm p' % lab, p_ledger(row.p_holm), ph)
# 判定（计划 2.3 (c)）：Holm p < 0.05 且比值 > 1 记「↓」；Holm p ≥ 0.05 记「=」；模式 6 = A ↓、B =、C ↓、D ↓
READ = {}
for key in FAM:
    row = RA.loc[key]
    assert not (row.p_holm < 0.05 and row.var_ratio < 1), '出现 ↑，按计划 2.5 节模式 7 另写'
    READ[key] = 'reduced' if (row.p_holm < 0.05 and row.var_ratio > 1) else 'not detected'
same('#81', '判定 A/B/C/D（模式 6）', '/'.join(READ[k] for k in FAM), 'reduced/not detected/reduced/reduced')
if BAD:
    raise SystemExit('表 split 与台账或重算不符：%s' % BAD)

ARM = [('plain', 'Plain', 'not aligned', 'global CUDA stream'),
       ('init', 'Init', 'aligned', 'global CUDA stream'),
       ('stream', 'Stream', 'not aligned', 'private generator'),
       ('full', 'Full', 'aligned', 'private generator')]
NAME = dict(plain='Plain', init='Init', stream='Stream', full='Full')
tex = [r'% 自动生成：python paper_extra_tables.py（611 天；实验 4，与台账 #81 核对通过；数字来自 r3_out/analyze_split_stats.csv）',
       r'\begin{table}[ht]', r'\centering', r'\small',
       r'\caption{Aligning one step at a time: the graph model against MASTER on CSI300 (16 seeds per arm, 611 days). '
       r'Plain: neither step aligned (the plain design); Init: initial values aligned (steps~\ref{step:build}--\ref{step:restore}), '
       r"the branch's dropout still on the global CUDA stream; Stream: built as in the plain design, the branch's dropout on a "
       r'private generator (step~\ref{step:private}); Full: the aligned design. '
       r'(a) $\sigma_d$: standard deviation of the per-seed difference from MASTER, in units of $10^{-3}$, with its chi-square 95\% '
       r'interval; $r$: per-seed correlation of the arm with MASTER. '
       r'(b) Ratios of the variances of the per-seed differences, with Pitman--Morgan 95\% intervals; Holm: adjusted $p$ over A--D; '
       r'bootstrap: seed bootstrap 95\% percentile interval (5,000 resamples), a check only. Reduced: Holm $p<0.05$; '
       r'not detected: 16 seeds do not separate the ratio from one. The reference ratio is not part of the Holm family.}',
       r'\label{tab:split}',
       r'\begin{tabular}{lllcr}', r'\toprule',
       r'\multicolumn{5}{l}{(a) Paired differences with MASTER} \\', r'\midrule',
       r'Arm & Initial values & Branch dropout & $\sigma_d$ [95\% CI] & $r$ \\', r'\midrule']
for k, nm, iv, dr in ARM:
    row = PR.loc[k]
    tex.append('%s & %s & %s & %s [%s, %s] & %s \\\\' % (nm, iv, dr, k3(row.sd), k3(row.sd_lo), k3(row.sd_hi), sgn(row.r, 3)))
tex += [r'\bottomrule', r'\end{tabular}', '', r'\medskip', '',
        # 2026-10-13：初版表头（Pitman--Morgan 95\%、Plain / Full (reference)）使 (b) 超宽 42.8pt，改短表头、「reference」移到 Reading 列
        r'\begin{tabular}{llrcccl}', r'\toprule',
        r'\multicolumn{7}{l}{(b) Variance ratios of the paired differences} \\', r'\midrule',
        r'& Comparison & Ratio & 95\% CI & Holm $p$ & Bootstrap & Reading \\', r'\midrule']
for key, (lab, *_r) in E81R.items():
    row = RA.loc[key]
    x, y = key
    if lab == 'ref':
        tex.append(r'\addlinespace')
        tex.append('& %s / %s & %.2f & [%.2f, %.2f] & -- & [%.2f, %.2f] & reference \\\\'
                   % (NAME[x], NAME[y], row.var_ratio, row.pm_lo, row.pm_hi, row.bs_lo, row.bs_hi))
    else:
        tex.append('%s & %s / %s & %.2f & [%.2f, %.2f] & %s & [%.2f, %.2f] & %s \\\\'
                   % (lab, NAME[x], NAME[y], row.var_ratio, row.pm_lo, row.pm_hi, p_tex(row.p_holm), row.bs_lo, row.bs_hi, READ[key]))
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
with open(os.path.join(OUTD, 'table_split.tex'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(tex) + '\n')
print('写入 %s' % os.path.join(OUTD, 'table_split.tex'))

# ============================== 实验 5：换主干（台账 #82） ==============================
print('=== 表 backbone（台账 #82）===')
SM = pd.read_csv('r3_out/backbone_summary.csv').set_index(['universe', 'backbone'])
BC = pd.read_csv('r3_out/backbone.csv')
BLOCKS = [('csi300', 'gru221'), ('csi300', 'transformer221'), ('csi800', 'gru221'), ('csi800', 'transformer221')]
assert list(SM.index) == BLOCKS and (SM.n == 16).all() and SM.complete.all(), 'backbone_summary.csv 不是四块齐全的 16 种子'


def nrow(U, bb, design):
    z = BC[(BC.universe == U) & (BC.backbone == bb) & (BC.design == design) & (BC.window.astype(str) == '611')]
    assert len(z) == 1, (U, bb, design)
    return z.iloc[0]


# 独立重算
DIR5 = dict(csi300='results_BB/results_BB300', csi800='results_BB/results_BB800')
p5, vr5 = [], []
for U, bb in BLOCKS:
    base = rk611_w('results_' + U, bb)
    arms = {}
    for arm in ('ffn', 'ffn_si'):
        v = []
        for s in SEEDS:
            z = pd.read_csv('%s/%s_%s_%d.csv' % (DIR5[U], bb, arm, s))
            assert int(z.seed.iloc[0]) == s and int(z.n_days_611.iloc[0]) == 611 and z.first_day_611.iloc[0] == START
            assert int(z.n_epoch.iloc[0]) == 25 and z.gpu.iloc[0] == 'NVIDIA GeForce RTX 5090'
            v.append(float(z.RankIC_611.iloc[0]))
        arms[arm] = np.array(v)
    du, da = arms['ffn'] - base, arms['ffn_si'] - base
    row = SM.loc[(U, bb)]
    close('#82', '%s %s 不对齐 SD' % (U, bb), du.std(ddof=1), row.sd_u)
    close('#82', '%s %s 对齐 SD' % (U, bb), da.std(ddof=1), row.sd_a)
    close('#82', '%s %s 不对齐 r' % (U, bb), np.corrcoef(arms['ffn'], base)[0, 1], row.r_u)
    close('#82', '%s %s 对齐 r' % (U, bb), np.corrcoef(arms['ffn_si'], base)[0, 1], row.r_a)
    vr5.append(du.var(ddof=1) / da.var(ddof=1))
    p5.append(pm_p(du, da))
for (U, bb), vr, p, ph in zip(BLOCKS, vr5, p5, holm(p5)):
    row = SM.loc[(U, bb)]
    close('#82', '%s %s 方差比' % (U, bb), vr, row.vr)
    close('#82', '%s %s PM p' % (U, bb), p, row.p_pm)
    close('#82', '%s %s Holm p' % (U, bb), ph, row.p_holm)

# 台账 #82 的字符串
E82 = {('csi300', 'gru221'): (('0.00537', '0.00397', '0.00831'), ('0.00103', '0.00076', '0.00160'), '-0.01', '+0.97',
                              '27.0', '9.2', '79.5', '1.8e-7', (59, 33, 138), (5, 4, 8)),
       ('csi300', 'transformer221'): (('0.00213', '0.00158', '0.00330'), ('0.00023', '0.00017', '0.00036'), '+0.85', '+1.00',
                                      '82.5', '29.1', '233.8', '2.3e-10', (12, 8, 24), (3, 3, 3)),
       ('csi800', 'gru221'): (('0.00416', '0.00308', '0.00644'), ('0.00064', '0.00047', '0.00099'), '+0.45', '+0.99',
                              '42.5', '15.6', '115.6', '6.0e-9', (36, 21, 84), (4, 3, 5)),
       ('csi800', 'transformer221'): (('0.00191', '0.00141', '0.00296'), ('0.00021', '0.00016', '0.00033'), '+0.83', '+1.00',
                                      '82.1', '27.6', '243.9', '3.4e-10', (10, 7, 20), (3, 3, 3))}
for key, (su, sa, ru, ra, vr, lo, hi, ph, nu, na) in E82.items():
    row = SM.loc[key]
    tag = '%s %s' % key
    for nm, got, want in (('不对齐 SD', row.sd_u, su[0]), ('不对齐 SD 下端', row.sd_u_lo, su[1]), ('不对齐 SD 上端', row.sd_u_hi, su[2]),
                          ('对齐 SD', row.sd_a, sa[0]), ('对齐 SD 下端', row.sd_a_lo, sa[1]), ('对齐 SD 上端', row.sd_a_hi, sa[2])):
        same('#82', '%s %s' % (tag, nm), f5(got), want)
        same('#82', '%s %s 表中 ×1e3' % (tag, nm), k3(got), '%.2f' % (1e3 * float(want)))
    same('#82', '%s r 不对齐' % tag, '%+.2f' % row.r_u, ru)
    same('#82', '%s r 对齐' % tag, '%+.2f' % row.r_a, ra)
    same('#82', '%s 方差比' % tag, '%.1f' % row.vr, vr)
    same('#82', '%s PM 下端' % tag, '%.1f' % row.pm_lo, lo)
    same('#82', '%s PM 上端' % tag, '%.1f' % row.pm_hi, hi)
    same('#82', '%s Holm p' % tag, p_ledger(row.p_holm), ph)
    assert row.p_holm < 0.05 and row.vr > 1, '%s 不是 ↓（计划 3.5 节：部分 ↓ 时论文写法不同）' % tag
    for nm, design, want in (('不对齐', 'unaligned', nu), ('对齐', 'aligned', na)):
        z = nrow(key[0], key[1], design)
        same('#82', '%s +0.002 所需种子 %s' % (tag, nm), '%d [%d, %d]' % (z.n_002, z.n_002_chi2_lo, z.n_002_chi2_hi), '%d [%d, %d]' % want)
# GRU：SD 之比 √R（台账 #82：CSI300 5.20、CSI800 6.52）
same('#82', 'GRU SD 之比 √R（两池）', '%.2f / %.2f' % (np.sqrt(SM.loc[('csi300', 'gru221')].vr), np.sqrt(SM.loc[('csi800', 'gru221')].vr)),
     '5.20 / 6.52')
if BAD:
    raise SystemExit('表 backbone 与台账或重算不符：%s' % BAD)

BBN = dict(gru221='GRU', transformer221='Transformer')
tex = [r'% 自动生成：python paper_extra_tables.py（611 天；实验 5，与台账 #82 核对通过；数字来自 r3_out/backbone_summary.csv 与 r3_out/backbone.csv）',
       r'\begin{table}[ht]', r'\centering', r'\small', r'\setlength{\tabcolsep}{3pt}',
       r'\caption{The capacity-only branch added before the output layer of the GRU and the Transformer with 221 inputs, '
       r'unaligned and aligned (16 seeds per arm, 611 days). $\sigma_d$: standard deviation of the per-seed difference from the '
       r'baseline of the same backbone, in units of $10^{-3}$, with its chi-square 95\% interval; $r$: per-seed correlation of the '
       r'extension with the baseline; variance ratio: unaligned over aligned, with its Pitman--Morgan 95\% interval; '
       r'Holm: adjusted $p$ over the four blocks; $n$: seeds needed to detect $+0.002$ with 80\% power '
       r'(paired $t$-test, two-sided $\alpha=0.05$).}',
       r'\label{tab:backbone}',
       # 2026-10-13：初版超宽 58.6pt；表头「Variance ratio」与「[95\% CI]」分两行，并照 table_main 的做法整体缩放到行宽
       r'\resizebox{\linewidth}{!}{\begin{tabular}{llcccccrrr}', r'\toprule',
       r'& & \multicolumn{2}{c}{$\sigma_d$ [95\% CI]} & \multicolumn{2}{c}{$r$} & Variance ratio & & \multicolumn{2}{c}{$n$} \\',
       r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){9-10}',
       r'Universe & Backbone & Unaligned & Aligned & Unal. & Al. & [95\% CI] & Holm $p$ & Unal. & Al. \\',
       r'\midrule']
prevU = None
for U, bb in BLOCKS:
    row = SM.loc[(U, bb)]
    zu, za = nrow(U, bb, 'unaligned'), nrow(U, bb, 'aligned')
    if prevU is not None and U != prevU:
        tex.append(r'\addlinespace')
    tex.append('%s & %s & %s [%s, %s] & %s [%s, %s] & %s & %s & %.1f [%.1f, %.1f] & %s & %d & %d \\\\'
               % (U.upper() if U != prevU else '', BBN[bb], k3(row.sd_u), k3(row.sd_u_lo), k3(row.sd_u_hi),
                  k3(row.sd_a), k3(row.sd_a_lo), k3(row.sd_a_hi), sgn(row.r_u, 2), sgn(row.r_a, 2),
                  row.vr, row.pm_lo, row.pm_hi, p_tex(row.p_holm), zu.n_002, za.n_002))
    prevU = U
tex += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
with open(os.path.join(OUTD, 'table_backbone.tex'), 'w', encoding='utf-8') as fh:
    fh.write('\n'.join(tex) + '\n')
print('写入 %s' % os.path.join(OUTD, 'table_backbone.tex'))
print('\n结果：两张表与台账 #81 #82 核对全部通过，独立重算一致')
