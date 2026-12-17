"""Offline A1 analysis. Run with python analysis/a1_decompose_paper.py."""

import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent / "a1_out"
OUT.mkdir(exist_ok=True)
MASTER = Path(__file__).resolve().parents[1]
POOLS = ("csi300", "csi800")
START, END = "2020-07-01", "2022-12-30"
N, K, B, RNG_SEED = 611, 16, 10_000, 20261214
LENGTHS = (20, 5, 10, 40, 60)
# A1 fixes ten quarters, so the two-sided 95% t critical value has 9 df.
T975_DF9 = 2.2621571628540993
COMPARISONS = (
    ("graph_gat", "base", "ordinary"),
    ("graph_gat_si", "base", "aligned"),
    ("graph_gat_rand_si", "base", "aligned"),
    ("base_ffn", "base", "ordinary"),
    ("base_ffn_si", "base", "aligned"),
    ("graph_gat", "graph_gat_rand", "matched"),
    ("gru221_ffn", "gru221", "ordinary"),
    ("gru221_ffn_si", "gru221", "aligned"),
    ("transformer221_ffn", "transformer221", "ordinary"),
    ("transformer221_ffn_si", "transformer221", "aligned"),
)


def read_arm(pool, tag):
    if tag.startswith(("gru221_ffn", "transformer221_ffn")):
        folder = MASTER / "results_BB" / ("results_BB" + pool[3:]) / "daily"
        files = [(folder / f"{tag}_{s}.csv", s) for s in range(K)]
    else:
        files = [(MASTER / "preds" / f"{pool}_{tag}_daily.csv", None)]
    parts = []
    for path, s in files:
        frame = pd.read_csv(path, usecols=["date", "seed", "tag", "RIC", "IC"])
        if not frame.tag.eq(tag).all() or (s is not None and not frame.seed.eq(s).all()):
            raise ValueError(f"Wrong tag or seed in {path}")
        parts.append(frame.loc[frame.date.between(START, END)])
    data = pd.concat(parts).set_index(["date", "seed"], verify_integrity=True)
    dates = data.index.get_level_values("date").unique().sort_values()
    expected = pd.MultiIndex.from_product([dates, range(K)], names=["date", "seed"])
    data = data.sort_index()
    if (len(dates) != N or (dates[0], dates[-1]) != (START, END)
            or not data.index.equals(expected)):
        raise ValueError(f"Incomplete date/seed panel for {pool}/{tag}")
    values = data[["RIC", "IC"]].to_numpy(dtype=float).reshape(N, K, 2)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite RIC/IC in {pool}/{tag}")
    return pd.to_datetime(dates), values


def read_panels():
    tags = dict.fromkeys(tag for ext, base, _ in COMPARISONS for tag in (ext, base))
    panels = {}
    calendar = None
    for pool in POOLS:
        for tag in tags:
            dates, panels[pool, tag] = read_arm(pool, tag)
            if calendar is None:
                calendar = dates
            elif not dates.equals(calendar):
                raise ValueError(f"Calendar mismatch for {pool}/{tag}")
    return calendar, panels


def verify_reference(panels):
    for pool, ref_mean, ref_sd in zip(POOLS, (0.002916, 0.003302), (0.001033, 0.000942)):
        d = (panels[pool, "graph_gat_si"] - panels[pool, "base"])[:, :, 0]
        mean = d.mean()
        se_seed = d.mean(axis=0).std(ddof=1) / math.sqrt(K)
        print(f"{pool} aligned GAT: mean={mean:.12f} SE_seed={se_seed:.12f}", flush=True)
        if abs(mean - ref_mean) > 0.5e-6 or abs(se_seed - ref_sd / 4) > 0.5e-6 / 4:
            raise ValueError(f"Reference mismatch for {pool}. Stopping before bootstrap.")


def resampling_design():
    # Common random draws across comparisons and metrics; independent day and seed streams.
    day_stream, seed_stream = np.random.SeedSequence(RNG_SEED).spawn(2)
    draws = {}
    for length, stream in zip(LENGTHS, day_stream.spawn(len(LENGTHS))):
        rng = np.random.default_rng(stream)
        draws[length] = rng.integers(0, N, size=(B, math.ceil(N / length)))
    seed_draws = np.random.default_rng(seed_stream).integers(0, K, size=(B, K))
    return draws, seed_draws


def circular_means(series, length, starts):
    """Prefix sums for full circular blocks and the truncated final block."""
    extended = np.concatenate([series, series[:length]], axis=0)
    prefix = np.concatenate([np.zeros_like(series[:1]), extended.cumsum(axis=0)])
    full = prefix[length:length + N] - prefix[:N]
    last_len = N - (starts.shape[1] - 1) * length
    last = prefix[last_len:last_len + N] - prefix[:N]
    result = np.empty((len(starts),) + series.shape[1:])
    for pos in range(0, len(starts), 256):
        part = starts[pos:pos + 256]
        result[pos:pos + len(part)] = (full[part[:, :-1]].sum(axis=1) + last[part[:, -1]]) / N
    return result


def nw_se(daily, lag):
    x = daily - daily.mean()
    total = x @ x
    for k in range(1, lag + 1):
        total += 2 * (1 - k / (lag + 1)) * (x[k:] @ x[:-k])
    return math.sqrt(total) / len(x)


def summarize(d, starts, seed_draws):
    daily = d.mean(axis=1)
    sd_seed = d.mean(axis=0).std(ddof=1)
    se_seed = sd_seed / math.sqrt(K)
    day_resampled = circular_means(d, 20, starts)
    se_time = day_resampled.mean(axis=1).std(ddof=1)
    joint = np.take_along_axis(day_resampled, seed_draws, axis=1).mean(axis=1)
    lo, hi = np.quantile(joint, [0.025, 0.975])
    return dict(n_days=N, n_seeds=K, mean=daily.mean(), SE_seed=se_seed,
                SE_time_block20=se_time, SE_time_NW20=nw_se(daily, 20),
                SE_joint=joint.std(ddof=1), CI_joint_lo=lo, CI_joint_hi=hi,
                seed_share=se_seed**2 / (se_seed**2 + se_time**2),
                joint_SE_if_infinite_seeds=se_time,
                seeds_needed_for_SEseed_le_half_SEtime=max(1, math.ceil((2 * sd_seed / se_time)**2)))


def sensitivity(daily, dates, draws):
    for length in LENGTHS[1:]:
        yield dict(method="circular_block", setting=str(length), n_days=N,
                   SE=circular_means(daily, length, draws[length]).std(ddof=1))
        yield dict(method="Newey_West", setting=str(length), n_days=N, SE=nw_se(daily, length))
    series = pd.Series(daily, index=dates)
    quarters = series.groupby(dates.to_period("Q")).mean()
    if len(quarters) != 10:
        raise ValueError("Expected ten calendar quarters")
    center, se = quarters.mean(), quarters.std(ddof=1) / math.sqrt(10)
    yield dict(method="quarter_t", setting="10_quarters_df9", n_days=N, mean=center,
               SE=se, CI_lo=center - T975_DF9 * se, CI_hi=center + T975_DF9 * se)
    for year, group in series.groupby(dates.year):
        yield dict(method="annual_mean", setting=str(year), n_days=len(group), mean=group.mean())


def make_figure(main, folder):
    # Keep the font cache local to the staged output directory.
    os.environ["MPLCONFIGDIR"] = str(folder)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    order = [1, 2, 4, 5, 7, 8, 9, 10, 3, 6]
    labels = ["Industry graph / plain", "Industry graph / aligned",
              "MASTER capacity  /  plain", "MASTER capacity  /  aligned",
              "GRU capacity  /  plain", "GRU capacity  /  aligned",
              "Transformer capacity  /  plain", "Transformer capacity  /  aligned",
              "Permuted graph / aligned", "Real vs. permuted graph / matched"]
    y = np.array([0, 1, 2.5, 3.5, 5, 6, 7.5, 8.5, 10, 11.5])
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 5.1), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.32, right=0.98, top=0.86, bottom=0.13, wspace=0.12)
    for ax, pool in zip(axes, POOLS):
        part = main[main.pool == pool].set_index("id").loc[order]
        ax.barh(y - 0.19, part.SE_seed * 1000, 0.32, color="0.18", label="Training seeds", zorder=2)
        ax.barh(y + 0.19, part.SE_time_block20 * 1000, 0.32, facecolor="white",
                edgecolor="0.18", linewidth=0.65, hatch="////", label="Trading days (20-day blocks)", zorder=2)
        ax.set_title(pool.upper(), fontsize=11, weight="bold", loc="left")
        ax.grid(axis="x", color="0.87", linewidth=0.55)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_yticks(y, labels)
        ax.set_xlim(left=0)
    axes[0].set_ylim(y[-1] + 0.8, -0.8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               ncol=2, frameon=False, bbox_to_anchor=(0.60, 1.0))
    fig.text(0.65, 0.035, "Standard error of the mean RankIC difference (× 10⁻³)", ha="center")
    fig.savefig(folder / "fig_uncertainty.pdf")
    fig.savefig(folder / "fig_uncertainty.png", dpi=220)
    plt.close(fig)


def main():
    start = perf_counter()
    dates, panels = read_panels()
    verify_reference(panels)
    draws, seed_draws = resampling_design()
    rows, appendix, ic = [], [], []
    for i, (ext, base, design) in enumerate(COMPARISONS, 1):
        for pool in POOLS:
            key = dict(id=i, pool=pool, extension=ext, baseline=base, design=design)
            diff = panels[pool, ext] - panels[pool, base]
            for idx, table in enumerate((rows, ic)):
                table.append({**key, **summarize(diff[:, :, idx], draws[20], seed_draws)})
            appendix.extend({**key, **r} for r in sensitivity(diff[:, :, 0].mean(axis=1), dates, draws))
    main_table = pd.DataFrame(rows)
    with TemporaryDirectory(dir=OUT) as tmp:
        folder = Path(tmp)
        for name, frame in (("main_table", main_table), ("ic_summary", pd.DataFrame(ic)),
                            ("sensitivity", pd.DataFrame(appendix))):
            frame.to_csv(folder / (name + ".csv"), index=False, float_format="%.16g")
        if os.getenv("A1_SKIP_FIGURE") != "1":
            make_figure(main_table, folder)
        for name in ("main_table.csv", "sensitivity.csv", "ic_summary.csv",
                     "fig_uncertainty.pdf", "fig_uncertainty.png"):
            if (folder / name).exists():
                (folder / name).replace(OUT / name)
    print(f"{len(rows)} RankIC, {len(ic)} IC, {len(appendix)} sensitivity rows; "
          f"B={B}, {perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
