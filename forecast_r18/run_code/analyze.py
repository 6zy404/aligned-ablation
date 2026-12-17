"""Seed-level paired analysis. Requires only NumPy and the standard library."""
import argparse
import csv
from functools import lru_cache
import io
import math
from pathlib import Path

import numpy as np

from data import ARMS, CHANNELS, load_result, verify_pair, write_text

DELTA_REL = 0.01   # plan R18: target difference = 1% of the baseline's mean test MSE
NODES, WEIGHTS = np.polynomial.legendre.leggauss(128)


def t_two_sided(t, df):
    """Integrate both Student tails after t = sqrt(df) cot(theta)."""
    if t == 0:
        return 1.0
    half = math.atan2(math.sqrt(df), abs(t)) / 2
    normalizer = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    mass = WEIGHTS @ np.sin(half * (1 + NODES)) ** (df - 1)
    return min(1.0, 2 * normalizer * half * float(mass))


@lru_cache(None)
def critical(df):
    low, high = 0.0, 16.0
    for _ in range(55):
        mid = (low + high) / 2
        if t_two_sided(mid, df) > 0.05:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def power(n, sd, delta):
    """Two-sided paired t power conditional on a chi-distributed denominator."""
    df = n - 1
    shift = delta * math.sqrt(n) / sd
    mode = math.sqrt(df - 1)
    lo, hi = max(0, mode - 12), mode + 12
    u = lo + (hi - lo) * (NODES + 1) / 2
    weights = WEIGHTS * np.exp((df - 1) * np.log(u) - u * u / 2
                               - ((df - 1) * math.log(max(mode, 1)) - mode * mode / 2))
    cutoffs = u * critical(df) / math.sqrt(df)
    probs = [0.5 * (math.erfc((c - shift) / math.sqrt(2))
                    + math.erfc((c + shift) / math.sqrt(2))) for c in cutoffs]
    return float(weights @ probs / weights.sum())


def required_n(sd, delta):
    if not sd:
        return None
    lo, hi = 2, 5000
    if power(hi, sd, delta) < 0.8:
        return ">5000"
    while lo < hi:
        mid = (lo + hi) // 2
        if power(mid, sd, delta) < 0.8:
            lo = mid + 1
        else:
            hi = mid
    return lo


def correlation(x, y):
    if len(x) < 2 or not np.ptp(x) or not np.ptp(y):
        return None
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1, 1))


def pitman_morgan(x, y):
    """Test equality of paired variances and invert the test for a pointwise CI."""
    result = dict(VR=None, VR_lo95=None, VR_hi95=None, r_PM=None, t_PM=None,
                  df_PM=len(x) - 2 if len(x) >= 3 else None, p_PM=None, p_Holm=None)
    if len(x) < 2:
        return result
    vx, vy = x.var(ddof=1), y.var(ddof=1)
    if not np.ptp(y):
        result["VR"] = math.inf if np.ptp(x) else None
        return result
    ratio = float(vx / vy) if np.ptp(x) else 0.0
    result["VR"] = ratio
    r = correlation(x, y)
    df = len(x) - 2
    if df < 1 or r is None or abs(r) == 1:
        return result
    # The two roots divided by the estimated ratio are reciprocal.
    k = 1 + 2 * (1 - r * r) * critical(df) ** 2 / df
    factor = k + math.sqrt((k - 1) * (k + 1))
    result.update(VR_lo95=ratio / factor, VR_hi95=ratio * factor)
    rho = correlation(x + y, x - y)
    if rho is not None:
        t = (rho * math.sqrt(df / (1 - rho * rho)) if abs(rho) < 1
             else math.copysign(math.inf, rho))
        result.update(r_PM=rho, t_PM=t, p_PM=t_two_sided(t, df))
    return result


def holm(rows):
    # Retain both planned hypotheses even if one dataset has no valid test.
    ordered = sorted((r for r in rows if r["p_PM"] is not None), key=lambda r: r["p_PM"])
    previous = 0.0
    for i, row in enumerate(ordered):
        previous = max(previous, min(1.0, (len(CHANNELS) - i) * row["p_PM"]))
        row["p_Holm"] = previous


def collect(out, dataset):
    complete, missing = {}, []
    context = None
    for seed in range(16):
        runs = {}
        for arm in ARMS:
            if not (out / dataset / f"{arm}_s{seed}.json").is_file():
                missing.append(f"{arm}_s{seed}")
                continue
            row = load_result(out, dataset, arm, seed)
            # GPU may differ between seeds (deviation log 2026-12-16: Weather split over two machines);
            # within a seed verify_pair still requires the same GPU for all three arms.
            current = (row["data_sha256"], row["torch_version"],
                       row["determinism"], row["sources"])
            if context is not None and current != context:
                raise ValueError(f"Mixed data or environments for {dataset}")
            context = current
            runs[arm] = row
        if len(runs) == 3:
            for arm in ARMS[1:]:
                verify_pair(runs["base"], runs[arm])
            complete[seed] = [runs[a]["test_mse"] for a in ARMS]
    return complete, missing


def summarize(dataset, complete, missing):
    n = len(complete)
    result = dict(dataset=dataset, n=n, seeds=" ".join(map(str, complete)),
                  missing=" ".join(missing))
    b, p, a = np.asarray(list(complete.values()), dtype=np.float64).reshape(-1, 3).T
    for key, v in zip("BPA", (b, p, a)):
        result[key + "_MSE"] = float(v.mean()) if n else None
        result[key + "_SD"] = float(v.std(ddof=1)) if n > 1 else None
    for key, v in (("P", p), ("A", a)):
        diff = v - b
        sd = float(diff.std(ddof=1)) if n > 1 and np.ptp(diff) else (0.0 if n > 1 else None)
        result[key + "_minus_B_mean"] = float(diff.mean()) if n else None
        result[key + "_minus_B_SD"] = sd
        result["r_" + key] = correlation(v, b)
        delta = DELTA_REL * float(b.mean()) if n else None
        result["planning_delta_mse"] = delta
        result[key + "_planning_n80_delta_1pct"] = required_n(sd, delta) if delta else None
    result.update(pitman_morgan(p - b, a - b))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    out = parser.parse_args().out
    if not out.is_dir():
        parser.error("OUT must exist")
    if abs(critical(2) - math.sqrt(2 * 0.95**2 / (1 - 0.95**2))) > 1e-10:
        raise ArithmeticError("Student integration check failed")
    rows, data = [], {}
    for dataset in CHANNELS:
        complete, missing = collect(out, dataset)
        data[dataset] = complete
        rows.append(summarize(dataset, complete, missing))
    holm(rows)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    lines = ["R18-C  |  Standardized test MSE at epoch 20",
             "Complete seed triples only. SD uses n-1. r_P and r_A correlate each arm with B.",
             "VR = Var(P-B)/Var(A-B). Two-sided Pitman-Morgan, pointwise 95% CI.",
             "Holm family size 2. NA means insufficient data or a degenerate statistic.",
             "Planning estimates only: 80% paired t power, two-sided alpha 0.05, "
             "target difference 1% of the baseline mean MSE, observed paired SD."]
    for row in rows:
        lines.append("")
        for k, v in row.items():
            if isinstance(v, float):
                v = f"{v:.10g}"
            lines.append(f"{k} = {'NA' if v is None else v}")
        lines.append("seed\tB\tP\tA")
        for seed, values in data[row["dataset"]].items():
            lines.append("\t".join(map(str, [seed, *values])))
    report = "\n".join(lines) + "\n"
    write_text(out / "summary.csv", buf.getvalue())
    write_text(out / "summary.txt", report)
    print(report, end="")


if __name__ == "__main__":
    main()
