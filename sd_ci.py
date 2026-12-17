"""16 个种子估计的标准差本身有多不确定（数字台账 #33，局限性一节用）。
正态假设下 (n−1)s²/σ² ~ χ²(n−1)，故 σ 的 95% 区间为 s·[√((n−1)/χ²₀.₉₇₅), √((n−1)/χ²₀.₀₂₅)]。
所需种子数与 SD² 成正比，区间平方即为所需种子数可能偏离的倍数。"""
import math
from scipy import stats

n = 16
lo = math.sqrt((n - 1) / stats.chi2.ppf(.975, n - 1))
hi = math.sqrt((n - 1) / stats.chi2.ppf(.025, n - 1))
print('n=%d：真实 SD 的 95%% 区间 = [%.3f, %.3f] × 样本 SD；所需种子数相应为 [%.2f, %.2f] 倍' % (n, lo, hi, lo ** 2, hi ** 2))
