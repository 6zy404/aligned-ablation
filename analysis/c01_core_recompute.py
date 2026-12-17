# Independent recomputation of core paired table + date-level uncertainty
import sys, numpy as np, pandas as pd
from scipy import stats
from pathlib import Path
P = str(Path(__file__).resolve().parents[1] / "preds") + "/"
lo, hi = "2020-07-01", "2022-12-30"
def load(u, t):
    d = pd.read_csv(P + f"{u}_{t}_daily.csv")
    d = d[(d.date >= lo) & (d.date <= hi)]
    return d.pivot(index="date", columns="seed", values="RIC")
rng = np.random.default_rng(20261214)
for u in ["csi300", "csi800"]:
    b = load(u, "base")
    print(f"\n== {u}: days={len(b)} seeds={list(b.columns)} base mean RIC by seed mean={b.mean().mean():.6f} sd={b.mean().std(ddof=1):.6f}")
    ens = b.mean(axis=1)  # not ensemble of preds, just avg daily RIC
    for t in ["graph_gat", "graph_gat_si"]:
        g = load(u, t)
        s = sorted(set(g.columns) & set(b.columns)); days = g.index.intersection(b.index)
        D = (g.loc[days, s] - b.loc[days, s])  # day x seed
        per_seed = D.mean(axis=0)
        tt = stats.ttest_1samp(per_seed, 0)
        # date-level: average over seeds, then daily series
        dd = D.mean(axis=1).values; n = len(dd)
        # Newey-West HAC se of mean, lag=5
        x = dd - dd.mean(); L = 5
        v = x @ x / n + 2 * sum((1 - l / (L + 1)) * (x[l:] @ x[:-l]) / n for l in range(1, L + 1))
        se_hac = np.sqrt(v / n)
        # stationary/circular block bootstrap over days (block 20)
        B, bl = 4000, 20; nb = int(np.ceil(n / bl)); bs = np.empty(B)
        for i in range(B):
            st = rng.integers(0, n, nb); idx = (st[:, None] + np.arange(bl)).ravel()[:n] % n
            bs[i] = dd[idx].mean()
        # two-way: resample seeds and day-blocks jointly
        Dv = D.values; k = Dv.shape[1]; bs2 = np.empty(B)
        for i in range(B):
            st = rng.integers(0, n, nb); idx = (st[:, None] + np.arange(bl)).ravel()[:n] % n
            ss = rng.integers(0, k, k); bs2[i] = Dv[np.ix_(idx, ss)].mean()
        yr = pd.Series(dd, index=pd.to_datetime(days)).groupby(lambda x: x.year).mean()
        print(f"{t:14s} k={k} mean={per_seed.mean():+.6f} seedSD={per_seed.std(ddof=1):.6f} pos={int((per_seed>0).sum())}/{k} t-p={tt.pvalue:.2e} | "
              f"dateHAC se={se_hac:.6f} z={dd.mean()/se_hac:.2f} | dayBoot95=[{np.percentile(bs,2.5):+.5f},{np.percentile(bs,97.5):+.5f}] "
              f"twoWay95=[{np.percentile(bs2,2.5):+.5f},{np.percentile(bs2,97.5):+.5f}] | by year " + " ".join(f"{y}:{v:+.5f}" for y, v in yr.items()))
