"""c11: checks of Proposition 2 and of the pilot step (2026-12-17). No retraining.

For each of the 16 plain-versus-aligned comparisons in the paper (eight stock-ranking blocks of
tab:budget, two further MASTER learning rates and four ViT runs of tab:lr, two forecasting
datasets of tab:forecast) it collects the 16 per-seed scores of the baseline B, the plain
extension P and the aligned extension A and writes
  c11_ratio_check.csv   arm SDs, r_P, r_A, observed variance ratio, equal-SD value (1-r_P)/(1-r_A)
  c11_pilot.csv         variance ratio from every k-seed subset (k = 4, 6, 8) against the ratio
                        from the remaining 16-k seeds (disjoint), and the k=4 percentiles used in the figure
  fig_ratio.pdf         (a) observed against equal-SD value; (b) 4-seed pilot range against 16-seed value
MASTER at 1e-5 in tab:lr is the graph comparison on CSI300 and is counted once.
Run from the package root: python analysis/c11_ratio_pilot.py [output_dir]
Requires numpy, pandas, matplotlib.
"""
import sys
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import a1_decompose_paper as a1  # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"


def stock(pool, tag):
    dates, scores = a1.read_arm(pool, tag)
    v = scores[:, :, 0]
    if v.shape != (611, 16):
        raise ValueError((pool, tag, v.shape))
    return v.mean(axis=0)


def collect():
    data = {}
    for name, base, ext in [("Industry graph (MASTER)", "base", "graph_gat"),
                            ("Capacity (MASTER)", "base", "base_ffn"),
                            ("Capacity (GRU)", "gru221", "gru221_ffn"),
                            ("Capacity (Transformer)", "transformer221", "transformer221_ffn")]:
        for pool in ("csi300", "csi800"):
            data[(f"{name}, {pool.upper()}", "stock")] = tuple(stock(pool, k) for k in (base, ext, ext + "_si"))
    lr = pd.read_csv(ROOT / "lr_r16/per_run.csv", dtype={"lr": str})
    lr = lr[lr.metric.isin(["611", "test acc"])]
    for (task, rate, source), g in lr.groupby(["task", "lr", "source"], sort=False):
        if task == "MASTER" and rate == "1e-5":
            continue  # same runs as the industry graph on CSI300
        w = g.pivot(index="seed", columns="arm", values="value").sort_index()
        if list(w.index) != list(range(16)):
            raise ValueError((task, rate, source))
        label = f"{task} lr {rate}" + (" (original)" if source.startswith("paper B2") else "")
        data[(label, "stock" if task == "MASTER" else "vit")] = tuple(w[k].to_numpy() for k in "BPA")
    fc = pd.read_csv(ROOT / "forecast_r18/per_run.csv")
    for ds, g in fc.groupby("dataset", sort=False):
        w = g.pivot(index="seed", columns="arm", values="test_mse").sort_index()
        if list(w.index) != list(range(16)):
            raise ValueError(ds)
        data[(ds, "forecast")] = tuple(w[k].to_numpy() for k in ("base", "plain", "aligned"))
    if len(data) != 16:
        raise ValueError(len(data))
    return data


def ratio(b, p, a):
    return np.var(p - b, ddof=1) / np.var(a - b, ddof=1)


def main():
    data = collect()
    rows, pilot, pct = [], [], []
    for (name, family), (b, p, a) in data.items():
        rp, ra = np.corrcoef(b, p)[0, 1], np.corrcoef(b, a)[0, 1]
        obs = ratio(b, p, a)
        rows.append(dict(comparison=name, family=family, sd_B=b.std(ddof=1), sd_P=p.std(ddof=1),
                         sd_A=a.std(ddof=1), r_P=rp, r_A=ra, observed=obs,
                         equal_sd=(1 - rp) / (1 - ra)))
        for k in (4, 6, 8):
            est = []
            for idx in itertools.combinations(range(16), k):
                i = list(idx)
                j = [s for s in range(16) if s not in idx]
                est.append((ratio(b[i], p[i], a[i]), ratio(b[j], p[j], a[j])))
            est = np.array(est)
            err = np.abs(np.log2(est[:, 0] / est[:, 1]))
            pilot.append(dict(comparison=name, k=k, n_splits=len(est), observed_16=obs,
                              within_2x=np.mean(err <= 1), within_4x=np.mean(err <= 2),
                              same_side_of_2=np.mean((est[:, 0] > 2) == (est[:, 1] > 2)),
                              p10=np.quantile(est[:, 0], .1), p50=np.median(est[:, 0]),
                              p90=np.quantile(est[:, 0], .9)))
    R = pd.DataFrame(rows)
    P = pd.DataFrame(pilot)
    R.to_csv(OUT / "c11_ratio_check.csv", index=False)
    P.to_csv(OUT / "c11_pilot.csv", index=False)

    fac = R.observed / R.equal_sd
    print(f"comparisons {len(R)}; observed/equal-SD factor {fac.min():.2f}-{fac.max():.2f}; "
          f"within 1.5x: {(np.maximum(fac, 1 / fac) <= 1.5).sum()}; observed above equal-SD: {(fac > 1).sum()}")
    print(f"log-log correlation {np.corrcoef(np.log(R.observed), np.log(R.equal_sd))[0, 1]:.3f}; "
          f"SD ratio P/B {(R.sd_P / R.sd_B).min():.2f}-{(R.sd_P / R.sd_B).max():.2f}, "
          f"A/B {(R.sd_A / R.sd_B).min():.2f}-{(R.sd_A / R.sd_B).max():.2f}")
    for k, g in P.groupby("k"):
        big, small = g[g.observed_16 > 10], g[g.observed_16 <= 10]
        print(f"k={k}: within 2x {g.within_2x.mean():.3f}, within 4x {g.within_4x.mean():.3f}; "
              f"same side of 2: ratio>10 {big.same_side_of_2.mean():.3f} ({len(big)}), "
              f"ratio<=10 {small.same_side_of_2.mean():.3f} ({len(small)})")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": AXIS,
                         "axes.linewidth": 0.6, "axes.labelcolor": INK2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "pdf.fonttype": 42,
                         "figure.facecolor": SURF, "axes.facecolor": SURF})
    colors = {"stock": C1, "vit": C2, "forecast": C3}
    labels = {"stock": "Stock ranking", "vit": "ViT on CIFAR-10", "forecast": "Forecasting"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw=dict(wspace=0.32, width_ratios=[1, 1.35]))
    ax = axes[0]
    lim = (0.4, 200)
    ax.plot(lim, lim, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=1)
    for fam in ("stock", "vit", "forecast"):
        g = R[R.family == fam]
        ax.scatter(g.equal_sd, g.observed, s=26, color=colors[fam], edgecolors=SURF, linewidths=0.8,
                   zorder=3, label=labels[fam])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel(r"Equal-SD value $(1-r_{\mathrm{P}})/(1-r_{\mathrm{A}})$")
    ax.set_ylabel("Observed variance ratio (16 seeds)")
    ax.set_title("(a) Proposition 2 with equal arm SDs", loc="left", fontsize=7.8, color=INK, pad=3)
    ax.legend(frameon=False, fontsize=6.6, loc="upper left", handletextpad=0.2)
    ax.set_aspect("equal")

    ax = axes[1]
    g = P[P.k == 4].merge(R[["comparison", "family"]], on="comparison").sort_values("observed_16")
    x = np.arange(len(g))
    for xi, row in zip(x, g.itertuples()):
        col = colors[row.family]
        ax.plot([xi, xi], [row.p10, row.p90], color=col, lw=2, solid_capstyle="round", alpha=0.45, zorder=2)
        ax.scatter([xi], [row.observed_16], s=22, color=col, edgecolors=SURF, linewidths=0.8, zorder=3)
    ax.axhline(2, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=1)
    ax.axhline(1, color=AXIS, lw=0.6, zorder=1)
    ax.set_yscale("log"); ax.set_ylim(0.1, 1000)
    ax.set_xticks(x); ax.set_xticklabels([])
    ax.set_xlabel("Comparisons, ordered by the 16-seed variance ratio")
    ax.set_ylabel("Variance ratio")
    ax.set_title("(b) Pilots of four seeds against all 16", loc="left", fontsize=7.8, color=INK, pad=3)
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "fig_ratio.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "c11_fig_ratio.png", dpi=200, bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    main()
