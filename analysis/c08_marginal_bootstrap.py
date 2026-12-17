"""c08: two statistical checks requested in the advisor's review of 2026-12-15 (items 2.4c and 2.4d).
2026-12-15. Uses only recorded per-seed RankIC values (611 test days); no retraining.

(1) Marginal spread of each extension: does alignment change the across-seed SD of the extension's own RankIC?
    For each of the 8 module-backbone-universe blocks of Table 1 (table_budget.tex): SD of the plain extension, SD of the
    aligned extension, their variance ratio, Pitman-Morgan test for two variances measured on the same seeds
    (both arms share the seed and hence the data order), Holm over the 8 blocks; Brown-Forsythe test as an unpaired check.
(2) Robustness of the plain/aligned variance ratio of the paired differences (Pitman-Morgan interval assumes normality):
    seed bootstrap, percentile and BCa 95% intervals (scipy.stats.bootstrap, paired, 10,000 resamples, seed 20261215).

Inputs (package copy): preds/{pool}_{tag}_daily.csv for MASTER arms and GRU/Transformer baselines, and
  results_BB/results_BB300|BB800/daily/{bb}_ffn[_si]_{s}.csv for GRU/Transformer extensions; each value is the mean
  daily RankIC over 2020-07-01..2022-12-30 (611 days). Requires numpy, pandas and scipy.
Check: paired-difference SDs must equal analysis/c03_budget.csv to 1e-12, otherwise stop.
Output: analysis/c08_marginal_bootstrap.csv and printed summary (Table S1 of Supplementary Material 1).
"""
import sys
import numpy as np, pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
from pathlib import Path
M = Path(__file__).resolve().parents[1]
HERE = M / 'analysis'
START, END, N, SEEDS = '2020-07-01', '2022-12-30', 611, list(range(16))
RT = dict(float_precision='round_trip')


def preds_means(pool, tag):
    d = pd.read_csv(f'{M}/preds/{pool}_{tag}_daily.csv', **RT)
    d = d[(d.date >= START) & (d.date <= END)]
    g = d.groupby('seed')
    assert sorted(g.groups) == SEEDS and (g.size() == N).all(), (pool, tag)
    return g.RIC.mean().loc[SEEDS].values


def bb_base(pool, bb):
    return preds_means(pool, bb)


def bb_arm(pool, bb, tag):
    od = {'csi300': 'results_BB300', 'csi800': 'results_BB800'}[pool]
    out = []
    for s in SEEDS:
        d = pd.read_csv(f'{M}/results_BB/{od}/daily/{bb}{tag}_{s}.csv', **RT)
        d = d[(d.date >= START) & (d.date <= END)]
        assert len(d) == N, (pool, bb, tag, s)
        out.append(d.RIC.mean())
    return np.array(out)


def pitman_morgan(x, y):
    """Equal variances of two paired variables: corr(x+y, x-y) = 0. Returns ratio var(x)/var(y), p, and the 95% interval
    obtained by inverting the test (same formula as analyze_backbone.py)."""
    n = len(x)
    vr = x.var(ddof=1) / y.var(ddof=1)
    rpm = np.corrcoef(x + y, x - y)[0, 1]
    t = rpm * np.sqrt((n - 2) / (1 - rpm ** 2))
    p = 2 * stats.t.sf(abs(t), n - 2)
    r = np.corrcoef(x, y)[0, 1]
    K = 1 + 2 * (1 - r ** 2) * stats.t.ppf(.975, n - 2) ** 2 / (n - 2)
    q = np.sqrt(K * K - 1)
    return vr, p, vr * (K - q), vr * (K + q)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj


blocks = []
for pool in ('csi300', 'csi800'):
    b = preds_means(pool, 'base')
    blocks.append(('Industry graph (MASTER)', pool, b, preds_means(pool, 'graph_gat'), preds_means(pool, 'graph_gat_si')))
    blocks.append(('Capacity branch (MASTER)', pool, b, preds_means(pool, 'base_ffn'), preds_means(pool, 'base_ffn_si')))
    for bb, nm in (('gru221', 'Capacity branch (GRU)'), ('transformer221', 'Capacity branch (Transformer)')):
        blocks.append((nm, pool, bb_base(pool, bb), bb_arm(pool, bb, '_ffn'), bb_arm(pool, bb, '_ffn_si')))

ref = pd.read_csv(f'{HERE}/c03_budget.csv', **RT)
modmap = {'Industry graph (MASTER)': 'Industry graph', 'Capacity branch (MASTER)': 'Capacity (MASTER)',
          'Capacity branch (GRU)': 'Capacity (GRU)', 'Capacity branch (Transformer)': 'Capacity (Transformer)'}
rows = []
for name, pool, b, xp, xa in blocks:
    dp, da = xp - b, xa - b
    r0 = ref[(ref.pool == pool) & (ref.module == modmap[name])].iloc[0]
    assert abs(dp.std(ddof=1) - r0.sd_plain) < 1e-12 and abs(da.std(ddof=1) - r0.sd_aligned) < 1e-12, (name, pool)
    # (1) marginal spread of the extension itself
    mvr, mp, mlo, mhi = pitman_morgan(xp, xa)
    bf = stats.levene(xp, xa, center='median').pvalue
    # (2) bootstrap of the paired-difference variance ratio
    stat = lambda u, v, axis=-1: np.var(u, ddof=1, axis=axis) / np.var(v, ddof=1, axis=axis)
    res = {}
    for meth in ('percentile', 'BCa'):
        bs = stats.bootstrap((dp, da), stat, paired=True, vectorized=True, n_resamples=10000, method=meth,
                             confidence_level=0.95, random_state=np.random.default_rng(20261215))
        res[meth] = bs.confidence_interval
    rows.append(dict(module=name, pool=pool,
                     sd_base=b.std(ddof=1), sd_ext_plain=xp.std(ddof=1), sd_ext_aligned=xa.std(ddof=1),
                     mean_ext_plain=xp.mean(), mean_ext_aligned=xa.mean(),
                     marg_var_ratio=mvr, marg_pm_lo=mlo, marg_pm_hi=mhi, marg_pm_p=mp, marg_bf_p=bf,
                     r_ext=np.corrcoef(xp, xa)[0, 1],
                     diff_var_ratio=dp.var(ddof=1) / da.var(ddof=1), diff_pm_lo=r0.lo, diff_pm_hi=r0.hi,
                     diff_bs_pct_lo=res['percentile'].low, diff_bs_pct_hi=res['percentile'].high,
                     diff_bs_bca_lo=res['BCa'].low, diff_bs_bca_hi=res['BCa'].high))
out = pd.DataFrame(rows)
out['marg_pm_p_holm'] = holm(out.marg_pm_p)
out.to_csv(f'{HERE}/c08_marginal_bootstrap.csv', index=False)
pd.set_option('display.width', 250)
print('(1) Marginal SD of the extension (x1e-3), variance ratio plain/aligned with Pitman-Morgan 95% CI, p, Holm p, Brown-Forsythe p')
for _, r in out.iterrows():
    print(f"{r.module:32s} {r.pool}  SD base {1e3*r.sd_base:.2f}  plain {1e3*r.sd_ext_plain:.2f}  aligned {1e3*r.sd_ext_aligned:.2f}  "
          f"ratio {r.marg_var_ratio:.2f} [{r.marg_pm_lo:.2f}, {r.marg_pm_hi:.2f}]  p {r.marg_pm_p:.3f}  Holm {r.marg_pm_p_holm:.3f}  BF p {r.marg_bf_p:.3f}  r {r.r_ext:+.2f}")
print('(2) Paired-difference variance ratio: Pitman-Morgan CI vs seed bootstrap (percentile, BCa)')
for _, r in out.iterrows():
    print(f"{r.module:32s} {r.pool}  {r.diff_var_ratio:6.1f}  PM [{r.diff_pm_lo:.1f}, {r.diff_pm_hi:.1f}]  "
          f"pct [{r.diff_bs_pct_lo:.1f}, {r.diff_bs_pct_hi:.1f}]  BCa [{r.diff_bs_bca_lo:.1f}, {r.diff_bs_bca_hi:.1f}]")
print('lower bounds: PM %.1f-%.1f, percentile %.1f-%.1f, BCa %.1f-%.1f' % (
    out.diff_pm_lo.min(), out.diff_pm_lo.max(), out.diff_bs_pct_lo.min(), out.diff_bs_pct_lo.max(),
    out.diff_bs_bca_lo.min(), out.diff_bs_bca_lo.max()))
print('marginal variance ratios range %.2f-%.2f; min raw p %.3f; min Holm p %.3f' % (
    out.marg_var_ratio.min(), out.marg_var_ratio.max(), out.marg_pm_p.min(), out.marg_pm_p_holm.min()))
