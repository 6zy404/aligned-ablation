"""c03: training-run budget table for the A-direction manuscript (2026-12-14; endpoint projections added 2026-12-15).
Per module and universe: paired-difference SD (plain vs aligned), variance ratio with Pitman-Morgan 95% CI,
seeds per arm to detect +0.002 RankIC (exact noncentral t, paired, two-sided 0.05, power 0.8).
MASTER-family arms from MASTER/preds daily files (611 days); GRU/Transformer from r3_out/backbone_summary.csv (checked against backbone.csv n)."""
import numpy as np, pandas as pd
from scipy import stats, optimize
from pathlib import Path
M = Path(__file__).resolve().parents[1]
START, END, N = '2020-07-01', '2022-12-30', 611

def seed_means(pool, tag):
    d = pd.read_csv(f'{M}/preds/{pool}_{tag}_daily.csv')
    d = d[(d.date >= START) & (d.date <= END)]
    g = d.groupby('seed')
    assert (g.size() == N).all(), (pool, tag, g.size().unique())
    return g.RIC.mean()

def pm_ci(x, y, alpha=0.05):
    n = len(x); tc = stats.t.ppf(1 - alpha / 2, n - 2)
    def t(theta):
        yy = np.sqrt(theta) * y
        r = np.corrcoef(x + yy, x - yy)[0, 1]
        return r * np.sqrt(n - 2) / np.sqrt(1 - r * r)
    est = np.var(x, ddof=1) / np.var(y, ddof=1)
    lo = optimize.brentq(lambda th: t(th) - tc, 1e-3, est)
    hi = optimize.brentq(lambda th: t(th) + tc, est, 1e5)
    return est, lo, hi

def n_needed(sd, delta=0.002, alpha=0.05, power=0.8, start=2):
    for n in range(start, 5000):
        df = n - 1; nc = delta / (sd / np.sqrt(n)); tc = stats.t.ppf(1 - alpha / 2, df)
        lo = stats.nct.cdf(-tc, df, nc)   # 2026-12-15: scipy returns nan for this negligible tail at large nc
        p = stats.nct.sf(tc, df, nc) + (lo if np.isfinite(lo) else 0.0)
        if p >= power: return n
    return np.nan

rows = []
for pool in ('csi300', 'csi800'):
    base = seed_means(pool, 'base')
    for mod, plain, al in (('Industry graph', 'graph_gat', 'graph_gat_si'), ('Capacity (MASTER)', 'base_ffn', 'base_ffn_si')):
        x = (seed_means(pool, plain) - base).values; y = (seed_means(pool, al) - base).values
        vr, lo, hi = pm_ci(x, y)
        sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
        rows.append(dict(pool=pool, module=mod, sd_plain=sx, sd_aligned=sy, vr=vr, lo=lo, hi=hi, n_plain=n_needed(sx), n_aligned=n_needed(sy)))
bb = pd.read_csv(f'{M}/r3_out/backbone_summary.csv')
for _, r in bb.iterrows():
    rows.append(dict(pool=r.universe, module={'gru221': 'Capacity (GRU)', 'transformer221': 'Capacity (Transformer)'}[r.backbone],
                     sd_plain=r.sd_u, sd_aligned=r.sd_a, vr=r.vr, lo=r.pm_lo, hi=r.pm_hi, n_plain=n_needed(r.sd_u), n_aligned=n_needed(r.sd_a)))
LO_F, HI_F = np.sqrt(15 / stats.chi2.ppf(.975, 15)), np.sqrt(15 / stats.chi2.ppf(.025, 15))   # 2026-12-15: SD chi-square 95% endpoints (df=15)
for r in rows:
    # endpoint projections search from three seeds, as the appendix power table and the package replay do
    r.update(n_plain_lo=n_needed(r['sd_plain'] * LO_F, start=3), n_plain_hi=n_needed(r['sd_plain'] * HI_F, start=3),
             n_aligned_lo=n_needed(r['sd_aligned'] * LO_F, start=3), n_aligned_hi=n_needed(r['sd_aligned'] * HI_F, start=3))
out = pd.DataFrame(rows)
order = ['Industry graph', 'Capacity (MASTER)', 'Capacity (GRU)', 'Capacity (Transformer)']
out['k'] = out.module.map(order.index); out = out.sort_values(['k', 'pool']).drop(columns='k')
out.to_csv(M / "analysis" / "c03_budget.csv", index=False)
print(out.to_string())
