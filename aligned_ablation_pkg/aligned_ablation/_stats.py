"""Paired variance inference using only the standard library."""

import math
from functools import lru_cache
from typing import Iterable, Tuple


@lru_cache(maxsize=128)
def _critical(df: int) -> float:
    """Return the 0.975 Student t quantile for positive integer df."""
    if df == 1:
        return math.tan(0.475 * math.pi)

    log_norm = (math.lgamma((df + 1) / 2) - math.lgamma(df / 2)
                - 0.5 * math.log(df * math.pi))

    def density(x):
        return math.exp(log_norm - (df + 1) / 2 * math.log1p(x * x / df))

    # For df >= 2 the quantile is below 5. Integrate only the central
    # mass on a short interval, avoiding truncation of heavy tails.
    lo, hi = 0.0, 5.0
    intervals = 1024
    for _ in range(48):
        t = (lo + hi) / 2
        h = t / intervals
        interior = math.fsum((4 if i % 2 else 2) * density(i * h)
                             for i in range(1, intervals))
        mass = h * (density(0) + interior + density(t)) / 3
        if mass < 0.475:
            lo = t
        else:
            hi = t
    return (lo + hi) / 2


def _center(values):
    if not all(map(math.isfinite, values)):
        raise ValueError("All differences must be finite")
    if min(values) == max(values):
        raise ValueError("Both samples must have positive variance")
    mean = math.fsum(values) / len(values)
    return [v - mean for v in values]


def paired_variance_ratio(
    plain_diff: Iterable[float], aligned_diff: Iterable[float]
) -> Tuple[float, float, float]:
    """Return (Var(plain)/Var(aligned), lower_95, upper_95).

    Pair differences by seed. The Pitman-Morgan interval assumes independent
    bivariate normal pairs. Perfect correlation gives the limiting point interval.
    """
    x, y = list(map(float, plain_diff)), list(map(float, aligned_diff))
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("Expected equal lengths and at least three pairs")
    x, y = _center(x), _center(y)
    xx = math.fsum(v * v for v in x)
    yy = math.fsum(v * v for v in y)
    xy = math.fsum(a * b for a, b in zip(x, y))
    ratio = xx / yy
    # The residual sum of squares gives 1 - r^2 without cancellation
    # when the paired differences are almost perfectly correlated.
    slope = xy / xx
    residual = math.fsum((b - slope * a) ** 2 for a, b in zip(x, y)) / yy
    df = len(x) - 2
    q = _critical(df) * math.sqrt(residual / df)
    # Invert the two-sided test. The roots relative to the estimate
    # are reciprocal, with log distance 2 * asinh(q).
    factor = (math.hypot(1, q) + q) ** 2
    return ratio, ratio / factor, ratio * factor
