"""R8-A post hoc RankIC variance components. Run offline with the analysis environment."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
MASTER = Path(__file__).resolve().parents[1]
A1_TABLE = OUT / "a1_out" / "main_table.csv"
POOLS = ("csi300", "csi800")
START, END = "2020-07-01", "2022-12-30"
T, N = 611, 16  # days, seeds
MAIN_LAG, OTHER_LAGS = 20, (5, 10, 40, 60)
BLOCK, B, RNG_SEED = 20, 10_000, 20261214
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
        files = [(folder / f"{tag}_{s}.csv", s) for s in range(N)]
    else:
        files = [(MASTER / "preds" / f"{pool}_{tag}_daily.csv", None)]
    parts = []
    for path, s in files:
        frame = pd.read_csv(path, usecols=["date", "seed", "tag", "RIC", "IC"])
        if not frame.tag.eq(tag).all() or (s is not None and not frame.seed.eq(s).all()):
            raise ValueError(f"Wrong tag or seed in {path}")
        parts.append(frame.loc[frame.date.between(START, END)])
    data = pd.concat(parts).set_index(["date", "seed"], verify_integrity=True).sort_index()
    dates = data.index.get_level_values("date").unique().sort_values()
    expected = pd.MultiIndex.from_product([dates, range(N)], names=["date", "seed"])
    if (len(dates) != T or (dates[0], dates[-1]) != (START, END)
            or not data.index.equals(expected)):
        raise ValueError(f"Incomplete date/seed panel for {pool}/{tag}")
    values = data[["RIC", "IC"]].to_numpy(dtype=float).reshape(T, N, 2)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite RIC/IC in {pool}/{tag}")
    return pd.to_datetime(dates), values[:, :, 0]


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
    return panels


def nw_lrv(series, lag):
    """Bartlett lag L, denominator T at every lag, no wrap-around."""
    x = series - series.mean()
    total = x @ x
    for k in range(1, lag + 1):
        total += 2 * (1 - k / (lag + 1)) * (x[k:] @ x[:-k])
    if not np.isfinite(total) or total < 0:
        raise ArithmeticError(f"Invalid Bartlett quadratic form at lag {lag}: {total}")
    return total / len(x)


def components(daily, by_seed, residual, lag):
    omega_e = np.mean([nw_lrv(r, lag) for r in residual.T]) * N / (N - 1)
    lrv = nw_lrv(daily, lag)
    seed_var = by_seed.var(ddof=1)
    a_raw = lrv - omega_e / N
    b_raw = seed_var - omega_e / T
    a, b = max(a_raw, 0.0), max(b_raw, 0.0)
    day_var = a / T
    interaction_var = omega_e / (N * T)
    seed_now_var = b / N + interaction_var
    total_se = math.sqrt(day_var + seed_now_var)
    day_se = math.sqrt(day_var)
    return dict(
        lag=lag, LRV_daily=lrv, Var_seed_means=seed_var, Omega_e=omega_e,
        Omega_a_raw=a_raw, Omega_a=a, Omega_a_truncated=(a_raw < 0),
        sigma_b2_raw=b_raw, sigma_b2=b, sigma_b2_truncated=(b_raw < 0),
        var_day=day_var, var_seed_main=b / N, var_interaction=interaction_var,
        SE_day_inf=day_se, SE_seed_now=math.sqrt(seed_now_var), SE_total_now=total_se,
        ratio_total_to_day_inf=total_se / day_se if day_se > 0 else np.nan,
        interaction_share_LRV=(omega_e / N) / lrv if lrv > 0 else np.nan,
    )


def a1_check(row, ref):
    """Check the saved A1 figures and the signed variance gap, including clipping."""
    key = (row["id"], row["pool"])
    for field in ("extension", "baseline", "design", "n_days", "n_seeds"):
        if row[field] != ref[field]:
            raise ValueError(f"A1 {key} mismatch in {field}")
    for field, value in (
        ("mean", row["mean"]),
        ("SE_time_NW20", math.sqrt(row["LRV_daily"] / T)),
        ("SE_seed", math.sqrt(row["Var_seed_means"] / N)),
        ("SE_time_block20", row["SE_day_block20"]),
    ):
        if not math.isclose(value, ref[field], rel_tol=1e-10, abs_tol=1e-14):
            raise ValueError(f"A1 {key} {field}: {value} vs {ref[field]}")
    a1_sum = ref["SE_time_NW20"] ** 2 + ref["SE_seed"] ** 2
    check_sum = row["var_day"] + row["Var_seed_means"] / N
    gap = a1_sum - check_sum
    expected = row["var_interaction"] - max(0.0, -row["Omega_a_raw"]) / T
    b_adjustment = max(0.0, -row["sigma_b2_raw"]) / N
    if (not math.isclose(gap, expected, rel_tol=1e-9, abs_tol=1e-17)
            or not math.isclose(row["SE_total_now"] ** 2, check_sum + b_adjustment,
                                rel_tol=1e-10, abs_tol=1e-17)):
        raise ArithmeticError(f"Variance identity failed for {key}")
    return dict(
        A1_SE_time_NW20=ref["SE_time_NW20"], A1_SE_seed=ref["SE_seed"],
        A1_var_sum=a1_sum, check_var_sum=check_sum, A1_minus_check=gap,
        gap_share_A1=gap / a1_sum if a1_sum > 0 else np.nan,
        expected_gap=expected, gap_error=gap - expected, b_clip_var_add=b_adjustment,
    )


def resampling_design():
    # Same streams as A1: block 20 uses child 0 of the day stream.
    day_stream, seed_stream = np.random.SeedSequence(RNG_SEED).spawn(2)
    rng = np.random.default_rng(day_stream.spawn(1)[0])
    starts = rng.integers(0, T, size=(B, math.ceil(T / BLOCK)))
    seeds = np.random.default_rng(seed_stream).integers(0, N, size=(B, N))
    return starts, seeds


def scaled(draws, source_var, target_se):
    if target_se == 0:
        return np.zeros_like(draws)
    if source_var <= 0:
        raise ArithmeticError("Cannot calibrate a constant bootstrap margin")
    return draws * (target_se / math.sqrt(source_var))


def bootstrap(daily, by_seed, starts, seeds, row):
    """Requested additive draws and a separate, model-calibrated diagnostic."""
    center = row["mean"]
    x = daily - center
    prefix = np.r_[0.0, np.cumsum(np.r_[x, x[:BLOCK]])]
    m = starts.shape[1] - 1
    tail = T - m * BLOCK
    full = prefix[BLOCK:BLOCK + T] - prefix[:T]
    last = prefix[tail:tail + T] - prefix[:T]
    day_delta = (full[starts[:, :m]].sum(axis=1) + last[starts[:, -1]]) / T
    offsets = by_seed - center
    seed_delta = offsets[seeds].mean(axis=1)
    additive = center + day_delta + seed_delta
    lo, hi = np.quantile(additive, [0.025, 0.975])

    # Exact conditional variances over uniform block starts and seed indices.
    # The raw additive margins both inherit interaction noise. For this extra
    # interval assign it once, to the seed margin, via fixed scale factors.
    day_var = (m * full.var(ddof=0) + last.var(ddof=0)) / T**2
    seed_var = offsets.var(ddof=0) / N
    calibrated = (center + scaled(day_delta, day_var, row["SE_day_inf"])
                  + scaled(seed_delta, seed_var, row["SE_seed_now"]))
    cal_lo, cal_hi = np.quantile(calibrated, [0.025, 0.975])
    return dict(
        block_days=BLOCK, B=B, rng_seed=RNG_SEED,
        SE_day_block20=day_delta.std(ddof=1), SE_additive=additive.std(ddof=1),
        CI_additive_lo=lo, CI_additive_hi=hi,
        CI_calibrated_lo=cal_lo, CI_calibrated_hi=cal_hi,
    )


def main():
    reference = pd.read_csv(A1_TABLE).set_index(["id", "pool"], verify_integrity=True)
    count = len(COMPARISONS) * len(POOLS)
    if len(reference) != count:
        raise ValueError(f"Expected {count} RankIC rows in {A1_TABLE}")
    panels = read_panels()
    starts, seeds = resampling_design()
    main_rows, sensitivity = [], []
    for i, (ext, base, design) in enumerate(COMPARISONS, 1):
        for pool in POOLS:
            d = panels[pool, ext] - panels[pool, base]
            daily, by_seed = d.mean(axis=1), d.mean(axis=0)
            center = daily.mean()
            residual = d - daily[:, None] - by_seed[None, :] + center
            key = dict(analysis="post hoc", metric="RankIC", id=i, pool=pool,
                       extension=ext, baseline=base, design=design,
                       start=START, end=END, n_days=T, n_seeds=N, mean=center)
            for lag in (MAIN_LAG, *OTHER_LAGS):
                row = {**key, **components(daily, by_seed, residual, lag)}
                if lag == MAIN_LAG:
                    row.update(bootstrap(daily, by_seed, starts, seeds, row))
                    row.update(a1_check(row, reference.loc[(i, pool), :]))
                    main_rows.append(row)
                else:
                    sensitivity.append(row)

    outputs = (("vc_main.csv", main_rows), ("vc_sensitivity.csv", sensitivity))
    with TemporaryDirectory(dir=OUT) as tmp:
        for name, rows in outputs:
            pd.DataFrame(rows).to_csv(Path(tmp) / name, index=False,
                                      float_format="%.16g", na_rep="NA")
        for name, _ in outputs:
            (Path(tmp) / name).replace(OUT / name)
    print(f"post hoc RankIC: {len(main_rows)} main rows (A1 checks passed), "
          f"{len(sensitivity)} sensitivity rows. Output: {OUT}")


if __name__ == "__main__":
    main()
