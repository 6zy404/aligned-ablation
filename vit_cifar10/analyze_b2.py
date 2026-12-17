"""B2 inference for 16 matched sets of five runs. Only NumPy and the standard library."""
import csv
import json
import math
from functools import lru_cache

import numpy as np

from b2 import ARMS, ROOT, SEEDS, load_result, result_path

DELTA = 0.2  # percentage points
NODES, WEIGHTS = np.polynomial.legendre.leggauss(128)


def t_two_sided(t, df):
    """P(|T_df| >= |t|). Substitute u = sqrt(df) cot(theta) in the t density."""
    if t == 0:
        return 1.0
    if math.isinf(t):
        return 0.0
    half = 0.5 * math.atan2(math.sqrt(df), abs(t))
    theta = half * (1 + NODES)
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(math.pi)
    return min(1.0, 2 * norm * half * float(WEIGHTS @ (np.sin(theta) ** (df - 1))))


@lru_cache(maxsize=None)
def critical(df):
    # All calls have df >= 2. Bisect on the two-sided tail probability.
    lo, hi = 0.0, 16.0
    for _ in range(55):
        mid = (lo + hi) / 2
        if t_two_sided(mid, df) > 0.05:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def power(n, sd):
    """Two-sided noncentral paired t power, integrating over U = sqrt(chi^2_df)."""
    df = n - 1
    nc = DELTA * math.sqrt(n) / sd
    # Given U, T = (Z + nc) sqrt(df) / U with Z standard normal.
    # U has density proportional to u^(df-1) exp(-u^2/2). Integrate within
    # 12 of its mode (log-density curvature <= -1), rescaling to avoid underflow.
    mode = math.sqrt(df - 1)
    lo, hi = max(0.0, mode - 12), mode + 12
    u = lo + (hi - lo) * (1 + NODES) / 2
    log_pdf = (df - 1) * np.log(u / mode) - (u * u - mode * mode) / 2
    mass = WEIGHTS * np.exp(log_pdf)
    cutoff = critical(df) * u / math.sqrt(df)
    root2 = math.sqrt(2)
    tails = np.array([
        0.5 * (math.erfc((c - nc) / root2) + math.erfc((c + nc) / root2))
        for c in cutoff
    ])
    return float(mass @ tails / mass.sum())


def required_n(sd):
    # Same search domain as MASTER/analyze_split.py:n_exact (paired case).
    if sd == 0:
        return "NA"
    lo, hi = 3, 5000
    while lo < hi:
        mid = (lo + hi) // 2
        if power(mid, sd) >= 0.8:
            hi = mid
        else:
            lo = mid + 1
    return lo if lo < 5000 else ">=5000"


def numerical_check():
    # df=2: P(|T| >= c) = 1 - c/sqrt(c^2+2). The chi-square denominator
    # is exponential, giving a closed-form power check even for nonzero nc.
    c = math.sqrt(2 * 0.95**2 / (1 - 0.95**2))
    expected = 1 - 0.95 * math.exp(-3 / (c * c + 2))
    if abs(critical(2) - c) > 1e-10 or abs(power(3, DELTA) - expected) > 1e-10:
        raise ArithmeticError("t distribution integration check failed")


def load_counts():
    counts = {arm: [] for arm in ARMS}
    environment = None
    missing = []
    for seed in SEEDS:
        fingerprint = None
        for arm in ARMS:
            if not result_path(arm, seed).is_file():
                missing.append(f"{arm}_s{seed}")
                continue
            row = load_result(arm, seed)
            current = (row["gpu"], row["torch_version"])
            if environment is not None and environment != current:
                raise ValueError(f"GPU model or torch version changed: {arm} s{seed}")
            environment = current
            if fingerprint is not None and fingerprint != row["data_choices_sha256"]:
                raise ValueError(f"Unmatched data order or augmentation: {arm} s{seed}")
            fingerprint = row["data_choices_sha256"]
            counts[arm].append(row["test_correct"])
    if missing:
        raise SystemExit("Incomplete B2 design. Missing runs: " + ", ".join(missing))
    return {arm: np.asarray(values, dtype=np.int64) for arm, values in counts.items()}


def correlation(x, y):
    if not np.ptp(x) or not np.ptp(y):
        return None
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1.0, 1.0))


def design_stats(arm, d, counts):
    # One correct prediction out of 10,000 is 0.01 percentage points.
    n = len(d)
    mean = float(d.mean()) / 100
    sd = float(d.std(ddof=1)) / 100
    width = critical(n - 1) * sd / math.sqrt(n)
    return dict(kind="arm", arm=arm, n=n, mean_pp=mean, sd_pp=sd,
                mean_lo_pp=mean - width, mean_hi_pp=mean + width,
                r_acc=correlation(counts[arm], counts["base"]),
                n80_delta_0_2_pp=required_n(sd))


def pitman_morgan(x, y, *, test=True):
    """Variance ratio Var(x)/Var(y) and pointwise 95% CI, paired by seed."""
    df = len(x) - 2
    result = dict(var_ratio=None, var_lo=None, var_hi=None, r_dd=None,
                  r_pm=None, t_pm=None, df_pm=df, p_pm=None, p_holm=None)
    r = correlation(x, y)
    if r is None:
        return result
    ratio = float(x.var(ddof=1) / y.var(ddof=1))
    # Invert the two-sided PM acceptance region. Its roots are reciprocal
    # after dividing by the sample ratio (MASTER/analyze_split.py:260-277).
    k = 1 + 2 * (1 - r**2) * critical(df)**2 / df
    factor = k + math.sqrt((k - 1) * (k + 1))
    result.update(var_ratio=ratio, var_lo=ratio / factor, var_hi=ratio * factor, r_dd=r)
    if not test:
        return result
    rpm = correlation(x + y, x - y)
    if rpm is None:
        return result
    t = (rpm * math.sqrt(df / (1 - rpm**2)) if abs(rpm) < 1
         else math.copysign(math.inf, rpm))
    result.update(r_pm=rpm, t_pm=t, p_pm=t_two_sided(t, df))
    return result


def holm(rows):
    """Step down over A-D only. Never shrink the planned family for a missing p."""
    ordered = sorted((row for row in rows if row["p_pm"] is not None),
                     key=lambda row: row["p_pm"])
    running = 0.0
    for i, row in enumerate(ordered):
        running = max(running, min(1.0, (len(rows) - i) * row["p_pm"]))
        row["p_holm"] = running


def summarize(counts):
    # Subtract integer counts first. This also preserves exact constant sums
    # and differences for the PM test; the ratios and r are scale invariant.
    d = {arm: counts[arm] - counts["base"] for arm in ARMS[1:]}
    arms = [design_stats(arm, values, counts) for arm, values in d.items()]
    ratios = []
    for label, x, y in (("A", "plain", "init"), ("B", "plain", "stream"),
                        ("C", "init", "full"), ("D", "stream", "full"),
                        ("ref", "plain", "full")):
        pm = pitman_morgan(d[x], d[y], test=(label != "ref"))
        ratios.append(dict(kind="ratio", comparison=label, numerator=x, denominator=y,
                           n=len(d[x]), **pm))
    holm(ratios[:4])
    for row in ratios:
        if row["comparison"] == "ref":
            reading = "reference"
        elif row["p_holm"] is None:
            reading = "undefined"
        elif row["p_holm"] >= 0.05:
            reading = "not detected"
        else:
            reading = "reduced" if row["var_ratio"] > 1 else "increased"
        row["reading"] = reading
    return arms, ratios


def interpretation(ratios):
    a, b, c, d, ref = ratios
    if any(row["p_holm"] is None for row in (a, b, c, d)):
        return "At least one primary test is undefined. No automatic conclusion."
    if ref["var_lo"] is not None and ref["var_lo"] > 1 and min(c["p_holm"], d["p_holm"]) < 0.05:
        return "在该任务上，对齐同样降低了配对差的离散度。"
    if all(row["p_holm"] >= 0.05 for row in (a, b, c, d)):
        return "在该任务上未检出对齐带来的精度提升。"
    return "结果未落入预设的两种判读情形，请逐项报告 A–D 与参照区间。"


def tex_num(value, signed=False):
    if value is None:
        return "--"
    return f"${value:+.3f}$" if signed else f"${value:.3f}$"


def tex_p(p):
    if p is None:
        return "--"
    if p < 0.05 and float(f"{p:.3g}") == 0.05:
        return r"$<0.05$"
    mantissa, e, exponent = f"{p:.3g}".partition("e")
    if e:
        return "$" + mantissa + r"\times 10^{" + str(int(exponent)) + "}$"
    return f"${mantissa}$"


def tex_ci(lo, hi):
    if lo is None or hi is None:
        return "--"
    return f"$[{lo:.3f}, {hi:.3f}]$"


def latex(arms, ratios):
    lines = [
        r"\begin{table}[ht]", r"\centering", r"\small",
        r"\caption{Aligning one step at a time for a gated MLP adapter on CIFAR-10 "
        r"(16 seeds per arm). Plain uses the ordinary construction and global dropout. "
        r"Init aligns initial values, Stream isolates adapter dropout, and Full does both. "
        r"(a) Final top-1 accuracy minus baseline ViT accuracy in percentage points (pp), "
        r"with a 95\% $t$ interval for the mean and sample SD. "
        r"$r$ correlates the two accuracies across seeds. $N_{80}$ is an "
        r"order-of-magnitude planning projection of the paired seeds needed for 80\% power "
        r"at $\Delta=0.2$ pp (two-sided paired $t$, $\alpha=0.05$). "
        r"(b) Variance ratios with pointwise 95\% intervals from Pitman--Morgan "
        r"test inversion. Holm adjusts the two-sided $p$-values over A--D. "
        r"Readings use Holm $p<0.05$. The reference contrast lies outside the Holm family. "
        r"We report its interval without a separate $p$-value.}",
        r"\label{tab:vit}",
        r"\begin{tabular}{lrrrrr}", r"\toprule",
        r"\multicolumn{6}{l}{(a) Paired differences with the baseline ViT} \\",
        r"\midrule",
        r"Arm & Mean (pp) & 95\% CI & SD (pp) & $r$ & $N_{80}$ \\",
        r"\midrule",
    ]
    for row in arms:
        n = row["n80_delta_0_2_pp"]
        n_tex = r"$\geq 5000$" if n == ">=5000" else str(n)
        cells = [row["arm"].capitalize(), tex_num(row["mean_pp"], signed=True),
                 tex_ci(row["mean_lo_pp"], row["mean_hi_pp"]), tex_num(row["sd_pp"]),
                 tex_num(row["r_acc"], signed=True), n_tex]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}", "", r"\medskip", "",
        r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrcccl}", r"\toprule",
        r"\multicolumn{7}{l}{(b) Variance ratios of the paired differences} \\",
        r"\midrule",
        r"& Comparison & Ratio & 95\% CI & PM $p$ & Holm $p$ & Reading \\",
        r"\midrule",
    ])
    for row in ratios:
        label = row["comparison"]
        if label == "ref":
            lines.append(r"\addlinespace")
            label = ""
        name = row["numerator"].capitalize() + " / " + row["denominator"].capitalize()
        cells = [label, name, tex_num(row["var_ratio"]), tex_ci(row["var_lo"], row["var_hi"]),
                 tex_p(row["p_pm"]), tex_p(row["p_holm"]), row["reading"]]
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(lines) + "\n"


def main():
    numerical_check()
    arms, ratios = summarize(load_counts())
    fields = list(dict.fromkeys([*arms[0], *ratios[0]]))
    with (ROOT / "b2_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(arms + ratios)
    (ROOT / "table_vit.tex").write_text(latex(arms, ratios), encoding="utf-8")
    print("Wrote b2_summary.csv and table_vit.tex")
    for row in ratios:
        print(f"{row['comparison']} {row['numerator']}/{row['denominator']}: "
              f"{row['reading']} (Holm p={row['p_holm']})")
    print(interpretation(ratios))


if __name__ == "__main__":
    main()
