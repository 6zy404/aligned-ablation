"""论文共用表格（两个方向通用）：
  表 A 方差谱：7 配置 × 16 种子，CSI300 / CSI800 的 RankIC 均值与标准差；
  表 B 功效表：检出 Δ 所需种子数（配对 t、双侧 α=0.05、功效 80%，精确非中心 t），
       21 对配置的中位数与范围；另列 CSI300 的「匹配随机图对照」与「对普通基线」两行。
每个数字先与 数字台账（#1 #13 #2 #2b #25 #26）核对，不符即停止。输出 paper/tables.tex、paper/table_A.csv、paper/table_B.csv。
2026-10-11（测试窗口改为 611 天）：台账核对值全部换成 611 天台账（#1 #13 #2 #2b #25 #26 #30 #40 #55），并新增表 B 三列
（匹配 / 对齐 / 普通，均为 CSI300）逐格对 #30 #55 的核对；开头断言输入是 611 天（每个种子 2020-07-01..2022-12-30），
因此只能在 w611/ 镜像里运行：cd w611 && python ../paper_tables.py [输出目录]。
在 MASTER/ 下对 619 天原始输入运行会在窗口断言处停止，不写任何文件；619 天版本见 paper/_bak_611_1011/paper_tables.py，
619 天数值见冻结台账 数字台账_619天口径_20261010.md。表 B 图注改为：后三列是 CSI300；匹配列是真实图对打乱图的对比，
不与 MASTER 比较；删去「对齐数据顺序」的说法（三种设计的数据顺序本来相同，SPEC G6）。"""
import os, sys, math, itertools, numpy as np, pandas as pd
from scipy import stats

T = ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']
NAME = {'gru158': ('GRU', 158), 'gru221': ('GRU', 221), 'lstm158': ('LSTM', 158), 'lstm221': ('LSTM', 221),
        'transformer158': ('Transformer', 158), 'transformer221': ('Transformer', 221), 'base': ('MASTER', 221)}
DELTAS = (0.002, 0.004, 0.006, 0.010)
R = 'backup_server'
# 2026-10-10：可选参数指定输出目录（默认 paper，行为不变）；用于把核对性重跑写到草稿目录，不覆盖 paper/。
OUTD = sys.argv[1] if len(sys.argv) > 1 else 'paper'
os.makedirs(OUTD, exist_ok=True)


def load(U):
    rows = [dict(tag=t, seed=s, RankIC=float(pd.read_csv('%s/results_%s/%s_%d.csv' % (R, U, t, s)).RankIC.iloc[0]))
            for t in T for s in range(16)]
    return pd.DataFrame(rows).pivot(index='seed', columns='tag', values='RankIC')[T]


def _pow2(tc, df, nc):
    """双侧功效 P(T>tc)+P(T<−tc)，T ~ 非中心 t(df, nc)。
    2026-10-10：scipy 1.17.1 的 nct.cdf(−tc, df, nc) 在 nc 较大（约 ≥7.5）时返回 nan，且随 nc 末位跳变；原写法把 nan
    当成「未达 80%」跳过该 n，种子数偏大且随 Δ 不单调（619 天表 B CSI300 Δ=0.010 的最少值因此印成 4，应为 3）。
    nan 时左尾改用等价式 P(T_{−nc} > tc) = nct.sf(tc, df, −nc)（网格核对：从不为 nan，与数值积分一致），并核对 nc>3、
    取值在解析上界 [0, Φ(−nc)] 内。左尾非 nan 时与原写法逐位相同。"""
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)
    assert not np.isnan(up), ('nct 右尾 nan', tc, df, nc)
    if np.isnan(lo):
        lo = stats.nct.sf(tc, df, -nc)
        assert nc > 3 and 0 <= lo <= stats.norm.cdf(-nc) * (1 + 1e-9), ('nct 左尾 nan 且替代值不可信', tc, df, nc, lo)
    return up + lo


def n_exact(sd, dd):  # 与 verify_all.py 相同：非中心 t，双尾
    prev = 0.0
    for n in range(3, 5000):
        df, tc, nc = n - 1, stats.t.ppf(.975, n - 1), dd / (sd / math.sqrt(n))
        p = _pow2(tc, df, nc)   # 2026-10-10：nan 安全；并核对功效随 n 单调不减，首个达到 0.8 的 n 即唯一交点
        assert p >= prev - 1e-12, ('功效随 n 下降', sd, dd, n, prev, p)
        if p >= .8:
            return n
        prev = p


BAD = []
def chk(item, what, got, want, tol):
    ok = abs(got - want) <= tol
    print('  %s %-4s %-34s 算得 %-10.5g 台账 %-10.5g' % ('OK ' if ok else '**不符**', item, what, got, want))
    if not ok: BAD.append((item, what))


M = {U: load(U) for U in ('csi300', 'csi800')}
# 2026-10-11：窗口断言。逐日文件（w611 由预测库生成）每个种子须为 611 天、首日 2020-07-01、末日 2022-12-30，
# 且逐日 RankIC 均值与结果文件的 RankIC 一致（容差 2e-6），否则停止（MASTER/ 下的 619 天输入在此停止）。
for U in M:
    for t in T:
        d = pd.read_csv('%s/daily_ic/%s_%s.csv' % (R, U, t)).groupby('seed')
        n, d0, d1 = d.date.nunique(), d.date.min(), d.date.max()
        assert list(n.index) == list(range(16)) and (n == 611).all() and (d0 == '2020-07-01').all() and (d1 == '2022-12-30').all(), \
            ('输入不是 611 天窗口 2020-07-01..2022-12-30（请在 w611/ 下运行）', U, t, n.unique(), d0.unique(), d1.unique())
        gap = np.abs(d.RIC.mean().values - M[U][t].values).max()
        assert gap < 2e-6, ('逐日 RankIC 均值与结果文件不符', U, t, gap)
print('窗口核对通过：2 池 × 7 配置 × 16 种子，均为 611 天（2020-07-01..2022-12-30），逐日均值与结果文件一致')
print('=== 核对台账（611 天）===')
# 2026-10-11：#1 #13 改为 611 天台账值；台账均值现给到 5 位小数，均值容差相应由 5e-5 收紧为 5e-6（半个末位）。
for U, item, sd_lo, sd_hi, mu_lo, mu_hi, ms, msd in (('csi300', '#1', .00278, .00451, .05294, .06936, .06936, .00451),
                                                    ('csi800', '#13', .00265, .00494, .04808, .05858, .05858, .00494)):
    sd, mu = M[U].std(ddof=1), M[U].mean()
    chk(item, U + ' SD 最小', sd.min(), sd_lo, 5e-6); chk(item, U + ' SD 最大', sd.max(), sd_hi, 5e-6)
    chk(item, U + ' 均值最小', mu.min(), mu_lo, 5e-6); chk(item, U + ' 均值最大', mu.max(), mu_hi, 5e-6)
    chk(item, U + ' MASTER 均值', mu['base'], ms, 5e-6); chk(item, U + ' MASTER SD', sd['base'], msd, 5e-6)

# 2026-10-11：#2 #2b 改为 611 天台账的精确法值（NaN 安全）。
POW, LEDGER = {}, {('csi300', .002): (10, 48, 83), ('csi300', .004): (5, 14, 23), ('csi300', .006): (4, 8, 12), ('csi300', .010): (3, 5, 6),
                   ('csi800', .002): (12, 30, 65), ('csi800', .004): (5, 9, 18), ('csi800', .006): (4, 6, 10), ('csi800', .010): (3, 4, 5)}
# 2026-10-10（619 天时的记录）：('csi300', .010) 的最少值 4 → 3。台账 #2 精确法的「0.010 4–6」本身是 nct 左尾 nan 的产物：
# transformer158−gru158 一对在 n=3 时功效已达 0.978（数值积分核对），但 n=3、4 的左尾为 nan，原循环跳到 5；
# 修正 _pow2 后该对为 3，21 对最少值随之为 3。数字台账.md #2 需同步改为 3–6（由台账负责人改）。
for U in M:
    dsd = [(M[U][b] - M[U][a]).std(ddof=1) for a, b in itertools.combinations(T, 2)]
    for dd in DELTAS:
        ne = [n_exact(s, dd) for s in dsd]; POW[(U, dd)] = (min(ne), int(np.median(ne)), max(ne))
        item = '#2' if U == 'csi300' else '#2b'
        for j, w in enumerate(('最少', '中位', '最多')):
            chk(item, '%s Δ=%.3f 所需种子 %s' % (U, dd, w), POW[(U, dd)][j], LEDGER[(U, dd)][j], 0)

base = M['csi300']['base'].values
gat = np.array([pd.read_csv('%s/results_B/graph_gat_%d.csv' % (R, s)).RankIC.iloc[0] for s in range(16)])
rnd = np.array([pd.read_csv('%s/results_B/graph_gat_rand_%d.csv' % (R, s)).RankIC.iloc[0] for s in range(16)])
sd_m, sd_b = (gat - rnd).std(ddof=1), (gat - base).std(ddof=1)
# 2026-10-11：#25 #26 改为 611 天台账值；差值 SD 台账现给到 5 位小数（0.00719），容差由 5e-5 收紧为 5e-6；
# 新增 #25 普通设计均值 +0.00301 与「按其自身效应」47 个种子（#25 #30）。
chk('#26', '真实图−随机图 均值', (gat - rnd).mean(), .00292, 5e-6); chk('#26', '真实图−随机图 差值 SD', sd_m, .00153, 5e-6)
chk('#26', '匹配对照 所需种子（+0.00292）', n_exact(sd_m, (gat - rnd).mean()), 5, 0)
chk('#25', '真实图−基线 均值', (gat - base).mean(), .00301, 5e-6)
chk('#25', '真实图−基线 差值 SD', sd_b, .00719, 5e-6)
chk('#25', '对普通基线 所需种子（按其自身均值）', n_exact(sd_b, (gat - base).mean()), 47, 0)
chk('#26', '对普通基线 所需种子（目标=实测真−随）', n_exact(sd_b, (gat - rnd).mean()), 50, 0)  # 用实测真−随均值（未取整）
if BAD:
    raise SystemExit('有 %d 项与台账不符，停止：%s' % (len(BAD), BAD))

# ---- 表 A ----
A = pd.DataFrame([dict(Model=NAME[t][0], Input=NAME[t][1],
                       **{'%s_%s' % (U, k): f(M[U][t]) for U in M for k, f in (('mean', np.mean), ('sd', lambda x: x.std(ddof=1)))})
                  for t in T])
A.to_csv(os.path.join(OUTD, 'table_A.csv'), index=False)
# ---- 表 B ----
# 2026-09-20：新增「共享初始化」一列（台账 #40）。同一改动（真实图 GAT）对原版 MASTER 的比较，
# 区别只在初始化/随机数流是否对齐：sd_si 为共享初始化后的配对差值 SD。
si = np.array([float(pd.read_csv('%s/results_SI300/graph_gat_si_%d.csv' % (R, s_)).RankIC.iloc[0]) for s_ in range(16)])
sd_si = (si - base).std(ddof=1)
chk('#40', '共享初始化 真实图−MASTER 均值', (si - base).mean(), .00292, 5e-6)   # 2026-10-11：611 天台账值
chk('#40', '共享初始化 差值 SD', sd_si, .00103, 5e-6)
chk('#40', '共享初始化 所需种子（按实测效应）', n_exact(sd_si, (si - base).mean()), 4, 0)
if BAD:
    raise SystemExit('有 %d 项与台账不符，停止：%s' % (len(BAD), BAD))
B = pd.DataFrame([dict(delta=dd, **{'%s_%s' % (U, k): POW[(U, dd)][j] for U in M for j, k in enumerate(('min', 'median', 'max'))},
                       matched=n_exact(sd_m, dd), shared_init=n_exact(sd_si, dd), vs_base=n_exact(sd_b, dd)) for dd in DELTAS])
for c in B.columns.drop('delta'):   # 2026-10-10：所需种子数必须随 Δ 单调不增（原 nan 问题曾使其不单调）
    assert (B[c].diff().dropna() <= 0).all(), ('表 B 随 Δ 不单调', c, B[c].tolist())
# 2026-10-11：表 B 三列（CSI300）逐格对 611 天台账 #30 #55：匹配（置换 42）7/4/3/3，对齐 5/3/3/3，普通 104/28/14/7
for c, item, want in (('matched', '#30', (7, 4, 3, 3)), ('shared_init', '#30', (5, 3, 3, 3)), ('vs_base', '#30', (104, 28, 14, 7))):
    for dd, g, w in zip(DELTAS, B[c], want):
        chk(item + '/#55', '表 B %s Δ=%.3f 所需种子' % (c, dd), g, w, 0)
if BAD:
    raise SystemExit('有 %d 项与台账不符，停止：%s' % (len(BAD), BAD))
B.to_csv(os.path.join(OUTD, 'table_B.csv'), index=False)

tex = [r'% 自动生成：cd w611 && python ../paper_tables.py（611 个测试日；数字台账 #1 #13 #2 #2b #25 #26 #30 #40 #55 已核对；图注 #33）',
       r'\begin{table}[t]', r'\centering', r'\caption{Seed variance of RankIC under the unified protocol (16 seeds per configuration).}',
       r'\label{tab:spectrum}', r'\begin{tabular}{llcccc}', r'\toprule',
       r'& & \multicolumn{2}{c}{CSI300} & \multicolumn{2}{c}{CSI800} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}',
       r'Model & Input & Mean & SD & Mean & SD \\', r'\midrule']
for _, r in A.iterrows():
    tex.append(r'%s & %d & %.4f & %.4f & %.4f & %.4f \\' % (r.Model, r.Input, r.csi300_mean, r.csi300_sd, r.csi800_mean, r.csi800_sd))
tex += [r'\midrule', r'SD range & & \multicolumn{2}{c}{%.4f--%.4f} & \multicolumn{2}{c}{%.4f--%.4f} \\' % (
            A.csi300_sd.min(), A.csi300_sd.max(), A.csi800_sd.min(), A.csi800_sd.max()),
        r'\bottomrule', r'\end{tabular}', r'\end{table}', '',
        r'\begin{table}[t]', r'\centering',
        r'\caption{Seeds needed to detect a RankIC difference $\Delta$ (paired $t$-test, two-sided $\alpha=0.05$, power 0.8, exact noncentral $t$). '
        # 2026-10-11：图注按 SPEC §4 改写：后三列均为 CSI300；匹配列是真实图对每日打乱图的对比，不与 MASTER 比较；
        # 对齐只写「继承初始权重与随机数流」，删去「数据顺序对齐」（三种设计的数据顺序本来相同，G6）；#33 的两个区间保留。
        r'CSI300/CSI800: median [min, max] over the 21 configuration pairs. The last three columns are for CSI300. '
        r'Matched: the graph model with the real vs.\ a daily-permuted industry graph (permutation seed 42), same architecture and seed; '
        r'this is the real-vs-permuted contrast, not a comparison with MASTER (with permutation seeds 1 and 2, $+0.002$ takes 7 and 8 seeds). '
        r'Aligned: graph model vs.\ MASTER, with the graph model inheriting the initial weights and random-number streams of MASTER. '
        r'Plain: graph model vs.\ MASTER with the same seed but without that alignment. These are post-hoc figures: 16 seeds pin a standard deviation '
        r'down only to a factor of 0.74--1.55, so each seed count is uncertain by a factor of about 0.55--2.4 and should be read as an order of magnitude.}',
        r'\label{tab:power}', r'\begin{tabular}{lccccc}', r'\toprule',
        r'$\Delta$ & CSI300 & CSI800 & Matched & Aligned & Plain \\', r'\midrule']
for _, r in B.iterrows():
    tex.append(r'%+.3f & %d [%d, %d] & %d [%d, %d] & %d & %d & %d \\' % (r.delta, r.csi300_median, r.csi300_min, r.csi300_max,
               r.csi800_median, r.csi800_min, r.csi800_max, r.matched, r.shared_init, r.vs_base))
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(OUTD, 'tables.tex'), 'w', encoding='utf-8').write('\n'.join(tex) + '\n')
print('\n全部核对通过；写入 %s/tables.tex、table_A.csv、table_B.csv' % OUTD)
print(A.to_string(index=False, float_format=lambda x: '%.5f' % x)); print(B.to_string(index=False))
