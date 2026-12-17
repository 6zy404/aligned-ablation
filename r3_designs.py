"""r3_designs：三种比较设计的同种子耦合与所需种子数（第三份审阅意见 03 / 04；2026-10-10）。
目的：
  (1) 直接比较（plain）中行业图 GAT 与 MASTER 的同种子相关：Pearson r 及 Fisher 95% 区间、Spearman、留一法范围；
      配对差值方差 / 独立随机流方差（var(g−b) / (var g + var b)）及种子自助 95% 区间；纯容量分支（不对齐）同样给出；
  (2) 用与 paper_tables.py 相同的精确非中心 t（配对 t、双侧 α=0.05、功效 0.8）算检出 +0.002 / +0.004 / +0.006 / +0.010
      所需种子数：plain（按种子配对）、plain 改用独立随机流（两臂方差相加；主值沿用配对算法 df=n−1，
      2026-10-10 起并列两样本 t df=2n−2 的值）、matched（graph_gat − graph_gat_rand，
      以及置换种子 1、2）、aligned（graph_gat_si − base）、对齐后的 matched（graph_gat_si − graph_gat_rand_si，补充）；
      纯容量分支 unaligned（base_ffn − base）、其独立随机流版本、aligned（base_ffn_si − base）；并给出每个配对差值的 SD、
      按实测均值所需种子数、+0.002 下的卡方预算区间（SD 乘 df=15 的 95% 因子）、plain 在 Fisher 区间端点 r 下的种子数。
输入：w611/backup_server/results_*/{tag}_{seed}.csv 的 RankIC（611 天，build_w611.py 由 preds/ 重算）；
      逐种子用 preds/{U}_{tag}_daily.csv 在 2020-07-01 起的 611 天上复算核对（不符即停止）。
      619 天对照块读原文件 backup_server/results_*/（服务器记录）。
窗口：611 天（2020-07-01..2022-12-30）。末尾单列 619 天对照块，只供脚注与核对，不得与 611 天数字混用。
输出：r3_out/designs_output.txt、r3_out/designs.csv（611 天，逐设计逐 Δ）。
用法：在 MASTER/ 下 python r3_designs.py（仅 CPU，约 10 秒）。"""
import math, os, sys
import numpy as np, pandas as pd
from scipy import stats

START, NDAY = '2020-07-01', 611
DELTAS = (0.002, 0.004, 0.006, 0.010)
NS = 16
DIRS = {'csi300': dict(base='results_csi300', graph_gat='results_B', graph_gat_rand='results_B',
                       graph_gat_rand1='results_S300', graph_gat_rand2='results_S300',
                       graph_gat_si='results_SI300', graph_gat_rand_si='results_SI300',
                       base_ffn='results_E300', base_ffn_si='results_E300'),
        'csi800': dict(base='results_csi800', graph_gat='results_B800', graph_gat_rand='results_B800',
                       graph_gat_rand1='results_S800', graph_gat_rand2='results_S800',
                       graph_gat_si='results_SI800', graph_gat_rand_si='results_SI800',
                       base_ffn='results_E800', base_ffn_si='results_E800')}
os.makedirs('r3_out', exist_ok=True)
sys.stdout.reconfigure(encoding='utf-8')
out = open('r3_out/designs_output.txt', 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()


def arm(U, tag, window):
    """16 个种子的 RankIC。window=611 读 w611 镜像并与 preds 逐日复算核对；619 读原服务器记录。"""
    root = 'w611/backup_server' if window == 611 else 'backup_server'
    v = np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (root, DIRS[U][tag], tag, s)).RankIC.iloc[0]) for s in range(NS)])
    d = pd.read_csv('preds/%s_%s_daily.csv' % (U, tag))
    assert sorted(d.seed.unique()) == list(range(NS)), (U, tag)
    if window == 611:
        d = d[d.date >= START]
        g = d.groupby('seed')
        assert g.size().eq(NDAY).all() and g.date.min().eq(START).all(), (U, tag, g.size().unique())
        mx = float(np.abs(g.RIC.mean().values - v).max())
        assert mx < 1e-12, (U, tag, mx)              # w611 结果文件与 preds 611 天逐日均值必须一致
    else:
        g = d.groupby('seed')
        assert g.size().eq(619).all(), (U, tag)
        mx = float(np.abs(g.RIC.mean().values - v).max())
        assert mx < 1e-5, (U, tag, mx)               # 本机推理与服务器记录（CONTEXT：约 1e-6）
    return v


def n_exact_raw(sd, dd):  # 逐字照抄 paper_tables.py / verify_all.py：非中心 t，双尾（只用于对照）
    for n in range(3, 5000):
        df, tc, nc = n - 1, stats.t.ppf(.975, n - 1), dd / (sd / math.sqrt(n))
        if 1 - stats.nct.cdf(tc, df, nc) + stats.nct.cdf(-tc, df, nc) >= .8:
            return n
    return 5000


NAN_FIX = []


def _pow2(tc, df, nc):
    """双侧功效 P(T>tc)+P(T<−tc)，T ~ 非中心 t(df, nc)。与 paper_tables.py 相同（2026-10-10 统一）：
    scipy 1.17 的 nct.cdf(-tc, df, nc) 在非中心参数较大时返回 nan，使原算法跳过本已达到功效的 n，
    结果随 Δ 不单调（例如 Δ=0.006 比 Δ=0.004 需要更多种子）。nan 时左尾改用等价式 P(T_{−nc} > tc) = nct.sf(tc, df, −nc)
    （网格核对：从不为 nan，与数值积分一致），并核对 nc>3、取值在解析上界 [0, Φ(−nc)] 内。"""
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)
    assert not np.isnan(up), ('nct 右尾 nan', tc, df, nc)
    if np.isnan(lo):
        lo = stats.nct.sf(tc, df, -nc)
        assert nc > 3 and 0 <= lo <= stats.norm.cdf(-nc) * (1 + 1e-9), ('nct 左尾 nan 且替代值不可信', tc, df, nc, lo)
        NAN_FIX.append((df, nc, lo))
    return up + lo


def n_exact(sd, dd, two_sample=False):
    """同一算法（配对 t、双侧 0.05、功效 0.8、精确非中心 t），功效用 nan 安全的 _pow2，并核对功效随 n 单调不减。
    two_sample=True（2026-10-10）：两臂各 n 个种子、独立随机流的两样本 t，df=2n−2；sd 取 √(var_a+var_b)，nc=Δ/(sd/√n) 不变。"""
    prev = 0.0
    for n in range(3, 5000):
        df = 2 * n - 2 if two_sample else n - 1
        tc, nc = stats.t.ppf(.975, df), dd / (sd / math.sqrt(n))
        p = _pow2(tc, df, nc)
        assert p >= prev - 1e-12, ('功效随 n 下降', sd, dd, n, prev, p)
        if p >= .8:
            return n
        prev = p
    return 5000                                      # 记作 5000 = 不少于 5000（paper_tables 的循环上限）


def fmt_n(n):
    if n is None or (isinstance(n, float) and np.isnan(n)):
        return '-'
    return '>=5000' if n >= 5000 else str(int(n))


LO_F = math.sqrt(15 / stats.chi2.ppf(.975, 15))     # SD 的 95% 区间因子（df=15）
HI_F = math.sqrt(15 / stats.chi2.ppf(.025, 15))


def coupling(name, a, b, rng):
    """同种子耦合：Pearson / Fisher 区间 / Spearman / 留一法 / 方差比及其种子自助区间。"""
    r, p = stats.pearsonr(a, b); rs, ps = stats.spearmanr(a, b)
    z = np.arctanh(r); se = 1 / math.sqrt(NS - 3); lo, hi = np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)
    loo = [np.corrcoef(np.delete(a, i), np.delete(b, i))[0, 1] for i in range(NS)]
    vr = (a - b).var(ddof=1) / (a.var(ddof=1) + b.var(ddof=1))
    bs = []
    for _ in range(5000):
        i = rng.integers(0, NS, NS)
        bs.append((a[i] - b[i]).var(ddof=1) / (a[i].var(ddof=1) + b[i].var(ddof=1)))
    bs = np.array(bs)
    say('  %-34s Pearson r=%+.3f (p=%#.2g, Fisher 95%% CI [%+.2f, %+.2f])  Spearman %+.3f (p=%#.2g)  留一法 r [%+.3f, %+.3f]' % (
        name, r, p, lo, hi, rs, ps, min(loo), max(loo)))
    say('  %-34s var(配对差值)/(var a + var b) = %.2f（种子自助 95%% [%.2f, %.2f]，P(>1)=%.2f）；SD_a %.5f  SD_b %.5f  SD_d %.5f  独立流 SD %.5f' % (
        '', vr, np.quantile(bs, .025), np.quantile(bs, .975), np.mean(bs > 1), a.std(ddof=1), b.std(ddof=1),
        (a - b).std(ddof=1), math.sqrt(a.var(ddof=1) + b.var(ddof=1))))
    return dict(r=r, p_r=p, r_lo=lo, r_hi=hi, rho=rs, p_rho=ps, loo_lo=min(loo), loo_hi=max(loo), var_ratio=vr,
                var_ratio_lo=np.quantile(bs, .025), var_ratio_hi=np.quantile(bs, .975))


def designs(U, window):
    A = {t: arm(U, t, window) for t in DIRS[U]}
    b = A['base']
    ind = lambda x, y: math.sqrt(x.var(ddof=1) + y.var(ddof=1))
    D = [  # (键, 说明, 配对差值或 None, 独立流时的 SD 或 None, 两臂（求 r）)
        ('plain', 'plain  graph_gat − base（按种子配对）', A['graph_gat'] - b, None, (A['graph_gat'], b)),
        ('plain_indep', 'plain  独立随机流（两臂方差相加）', None, ind(A['graph_gat'], b), None),
        ('matched42', 'matched graph_gat − graph_gat_rand（置换 42）', A['graph_gat'] - A['graph_gat_rand'], None, (A['graph_gat'], A['graph_gat_rand'])),
        ('matched1', 'matched graph_gat − graph_gat_rand1（置换 1）', A['graph_gat'] - A['graph_gat_rand1'], None, (A['graph_gat'], A['graph_gat_rand1'])),
        ('matched2', 'matched graph_gat − graph_gat_rand2（置换 2）', A['graph_gat'] - A['graph_gat_rand2'], None, (A['graph_gat'], A['graph_gat_rand2'])),
        ('aligned', 'aligned graph_gat_si − base', A['graph_gat_si'] - b, None, (A['graph_gat_si'], b)),
        ('aligned_matched', '（补充）graph_gat_si − graph_gat_rand_si', A['graph_gat_si'] - A['graph_gat_rand_si'], None, (A['graph_gat_si'], A['graph_gat_rand_si'])),
        ('cap_unaligned', '容量 unaligned base_ffn − base', A['base_ffn'] - b, None, (A['base_ffn'], b)),
        ('cap_unaligned_indep', '容量 unaligned 独立随机流', None, ind(A['base_ffn'], b), None),
        ('cap_aligned', '容量 aligned base_ffn_si − base', A['base_ffn_si'] - b, None, (A['base_ffn_si'], b)),
    ]
    rows = []
    for key, name, d, sd_ind, pair in D:
        sd = d.std(ddof=1) if d is not None else sd_ind
        m = d.mean() if d is not None else np.nan
        r = np.corrcoef(*pair)[0, 1] if pair is not None else np.nan
        ns = {dd: n_exact(sd, dd) for dd in DELTAS}
        # 2026-10-10：独立随机流行另算两样本 t（df=2n−2）的种子数，与主值（沿用配对算法 df=n−1）并列
        ns2 = {dd: n_exact(sd, dd, two_sample=True) if d is None else np.nan for dd in DELTAS}
        nraw = {dd: n_exact_raw(sd, dd) for dd in DELTAS}
        nobs = n_exact(sd, abs(m)) if d is not None and abs(m) > 1e-6 else None
        rows.append(dict(universe=U, window=window, design=key, label=name, mean=m, sd_diff=sd, r_arms=r,
                         pos=int((d > 0).sum()) if d is not None else np.nan,
                         **{'n_%.3f' % dd: ns[dd] for dd in DELTAS},
                         **{'n2s_%.3f' % dd: ns2[dd] for dd in DELTAS},
                         **{'n_raw_%.3f' % dd: nraw[dd] for dd in DELTAS},
                         n_obs=nobs, n002_chi2_lo=n_exact(sd * LO_F, .002), n002_chi2_hi=n_exact(sd * HI_F, .002)))
    return A, pd.DataFrame(rows)


def show(R):
    say('  %-46s %9s %8s %6s %5s | %6s %6s %6s %6s | %8s | %s' % ('设计', '均值', '差值SD', 'r', '正数',
        'n+.002', 'n+.004', 'n+.006', 'n+.010', 'n(实测)', '+0.002 卡方区间'))
    for _, x in R.iterrows():
        say('  %-46s %9s %8.5f %6s %5s | %6s %6s %6s %6s | %8s | [%s, %s]' % (
            x.label, '-' if pd.isna(x['mean']) else '%+.5f' % x['mean'], x.sd_diff,
            '-' if pd.isna(x.r_arms) else '%+.2f' % x.r_arms, '' if pd.isna(x.pos) else '%d/16' % x.pos,
            *[fmt_n(x['n_%.3f' % dd]) for dd in DELTAS], fmt_n(x.n_obs),
            fmt_n(x.n002_chi2_lo), fmt_n(x.n002_chi2_hi)))
        if not pd.isna(x['n2s_%.3f' % DELTAS[0]]):   # 2026-10-10：独立随机流行下方并列两样本 t（df=2n−2）
            say('  %-46s %9s %8s %6s %5s | %6s %6s %6s %6s |' % ('  └ 同上，两样本 t（df=2n−2，每臂 n 个种子）', '', '', '', '',
                *[fmt_n(x['n2s_%.3f' % dd]) for dd in DELTAS]))
    diff = ['%s Δ=%.3f：原算法 %s / 修正 %s' % (x.design, dd, fmt_n(x['n_raw_%.3f' % dd]), fmt_n(x['n_%.3f' % dd]))
            for _, x in R.iterrows() for dd in DELTAS if x['n_raw_%.3f' % dd] != x['n_%.3f' % dd]]
    say('  paper_tables.n_exact 原算法（2026-10-10 修正前，nct 左尾 nan）与修正后不同的格：%s' % ('；'.join(diff) if diff else '无'))


say('r3_designs（2026-10-10）：比较设计与所需种子数。窗口 611 天（%s 起），16 个种子；精确非中心 t，配对，双侧 α=0.05，功效 0.8' % START)
say('卡方预算区间：SD × [%.3f, %.3f]（df=15 的 95%% 区间）后重算 +0.002 所需种子' % (LO_F, HI_F))
say('独立随机流两行的口径（2026-10-10）：主值沿用配对 t 的算法（df=n−1，差值 SD 取 √(var_a+var_b)），偏保守；'
    '其下一行「└」为两样本 t（每臂 n 个种子，df=2n−2，nc 相同）的种子数')
rng = np.random.default_rng(20261010)
ALL = []
for U in ('csi300', 'csi800'):
    say('\n==================== %s（611 天）====================' % U.upper())
    A, R = designs(U, 611)
    say('[同种子耦合]')
    cp = coupling('plain graph_gat vs base', A['graph_gat'], A['base'], rng)
    cc = coupling('容量 unaligned base_ffn vs base', A['base_ffn'], A['base'], rng)
    # plain 种子数对 r 的敏感性：r 取 Fisher 区间端点（两臂 SD 不变）
    sa, sb = A['graph_gat'].std(ddof=1), A['base'].std(ddof=1)
    for lab, rr in (('Fisher 下端', cp['r_lo']), ('点估计', cp['r']), ('r=0（独立流）', 0.0), ('Fisher 上端', cp['r_hi'])):
        sdd = math.sqrt(sa ** 2 + sb ** 2 - 2 * rr * sa * sb)
        extra = '（配对算法 df=n−1；两样本 t df=2n−2 为 %s 个）' % fmt_n(n_exact(sdd, .002, two_sample=True)) if rr == 0.0 else ''
        say('  plain 在 r=%+.2f（%s）时：差值 SD %.5f → +0.002 需 %s 个种子%s' % (rr, lab, sdd, fmt_n(n_exact(sdd, .002)), extra))
    say('[所需种子数]')
    show(R)
    pl, al = R.set_index('design').loc['plain'], R.set_index('design').loc['aligned']
    pi = R.set_index('design').loc['plain_indep']
    say('  方差缩减：plain/aligned = %.1f 倍；独立流/aligned = %.1f 倍；容量 unaligned/aligned = %.1f 倍' % (
        (pl.sd_diff / al.sd_diff) ** 2, (pi.sd_diff / al.sd_diff) ** 2,
        (R.set_index('design').loc['cap_unaligned'].sd_diff / R.set_index('design').loc['cap_aligned'].sd_diff) ** 2))
    for k, v in cp.items():
        R['plain_' + k] = v
    for k, v in cc.items():
        R['cap_' + k] = v
    ALL.append(R)
pd.concat(ALL).to_csv('r3_out/designs.csv', index=False)

say('\n==================== 619 天对照（原服务器记录；仅供脚注与核对，不与上面的 611 天数字混用）====================')
rng619 = np.random.default_rng(20261010)
for U in ('csi300', 'csi800'):
    say('--- %s（619 天）---' % U.upper())
    A, R = designs(U, 619)
    coupling('plain graph_gat vs base [619]', A['graph_gat'], A['base'], rng619)
    coupling('容量 unaligned base_ffn vs base [619]', A['base_ffn'], A['base'], rng619)
    show(R)
say('\nnct 左尾 nan、改用 nct.sf(tc, df, −nc) 的次数：%d（nc 最小 %s，替代值最大 %s）' % (
    len(NAN_FIX), '%.2f' % min(x[1] for x in NAN_FIX) if NAN_FIX else '-', '%.1e' % max(x[2] for x in NAN_FIX) if NAN_FIX else '-'))
say('\n输出：r3_out/designs_output.txt、r3_out/designs.csv')
out.close()
