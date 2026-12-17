"""r3_plan_seeds：补实验分析计划（补实验分析计划.md，2026-10-13）里「为什么用 16 个种子」的数字。
目的：两个服务器补实验（实验 4 拆分对齐、实验 5 换主干）的主估计量是「与基线按种子配对的差值 SD」及「两种做法差值方差之比」，
      不是平均增益是否显著。这里算 n = 8 与 n = 16 时这些量能估多准：
  (1) 配对差值 SD 的卡方 95% 区间倍数（正态假设，df = n − 1）：SD × [lo, hi]；
  (2) 两个相关差值的方差之比：Pitman–Morgan 检验反解出的 95% 区间倍数（两差值的样本相关 r = 0 时最宽：比值 × [K − √(K²−1), K + √(K²−1)]，
      K = 1 + 2(1 − r²)t²/(n − 2)，t 为 df = n − 2 的 0.975 分位）；另列两独立样本 F 区间作对照；
  (3) Pitman–Morgan 检验（双侧 α = 0.05）的功效：给定真实方差比 λ 与两差值的真实相关 ρ，蒙特卡洛 20000 次（二元正态，种子 20261013），
      并用 Fisher z 近似反解 80% 功效所需的最小 λ（ρ = 0 最保守）。
输入：无（只用 scipy 分布函数与模拟）。窗口：与窗口无关。
输出：r3_out/plan_seeds_output.txt（覆盖写）。
用法：在 MASTER/ 下 CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 python r3_plan_seeds.py（仅 CPU，约 10 秒）"""
import math, os, sys
import numpy as np
from scipy import stats, optimize

HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(HERE, 'r3_out'), exist_ok=True)
OUT = open(os.path.join(HERE, 'r3_out', 'plan_seeds_output.txt'), 'w', encoding='utf-8')
sys.stdout.reconfigure(encoding='utf-8')


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True); OUT.write(s + '\n'); OUT.flush()


NS = (8, 16)
say('r3_plan_seeds（2026-10-13）：n = 8 与 n = 16 时配对差值 SD 与方差之比的估计精度（补实验分析计划.md 第 4 节）')

say('\n(1) 配对差值 SD 的卡方 95% 区间倍数（df = n − 1）')
for n in NS:
    df = n - 1
    lo, hi = math.sqrt(df / stats.chi2.ppf(.975, df)), math.sqrt(df / stats.chi2.ppf(.025, df))
    say('  n=%2d：SD × [%.3f, %.3f]，上下端之比 %.2f；方差 × [%.3f, %.3f]' % (n, lo, hi, hi / lo, lo ** 2, hi ** 2))


def pm_factor(n, r):
    t = stats.t.ppf(.975, n - 2)
    K = 1 + 2 * (1 - r ** 2) * t ** 2 / (n - 2)
    return K - math.sqrt(K * K - 1), K + math.sqrt(K * K - 1)


say('\n(2) 方差之比的 95% 区间倍数：Pitman–Morgan 反解（两差值样本相关 r），对照两独立样本 F 区间')
for n in NS:
    f = stats.f.ppf(.975, n - 1, n - 1)
    say('  n=%2d：PM r=0 比值 × [%.3f, %.3f]；PM r=0.5 × [%.3f, %.3f]；独立样本 F × [%.3f, %.3f]'
        % ((n,) + pm_factor(n, 0.0) + pm_factor(n, 0.5) + (1 / f, f)))


def pm_p(x, y):
    n = len(x)
    r = np.corrcoef(x + y, x - y)[0, 1]
    t = r * math.sqrt((n - 2) / (1 - r * r))
    return 2 * stats.t.sf(abs(t), n - 2)


def mc_power(n, lam, rho, reps=20000, seed=20261013):
    rng = np.random.default_rng(seed)
    cov = np.array([[lam, rho * math.sqrt(lam)], [rho * math.sqrt(lam), 1.0]])
    L = np.linalg.cholesky(cov)
    z = rng.standard_normal((reps, n, 2)) @ L.T
    x, y = z[..., 0], z[..., 1]
    a, b = x + y, x - y
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
    t = r * np.sqrt((n - 2) / (1 - r * r))
    return float(np.mean(2 * stats.t.sf(np.abs(t), n - 2) < 0.05))


def rho_pm(lam, rho):
    return (lam - 1) / math.sqrt((lam + 1) ** 2 - 4 * rho ** 2 * lam)


def fisher_power(n, lam, rho):
    z = math.atanh(rho_pm(lam, rho)) * math.sqrt(n - 3)
    return stats.norm.cdf(z - 1.959964) + stats.norm.cdf(-z - 1.959964)


# 自检：模拟函数与逐样本 pm_p 一致（同一组数据）
_rng = np.random.default_rng(1)
_x, _y = _rng.standard_normal(16) * 2, _rng.standard_normal(16)
_a, _b = _x + _y, _x - _y
_r = np.corrcoef(_a, _b)[0, 1]
assert abs(2 * stats.t.sf(abs(_r * math.sqrt(14 / (1 - _r * _r))), 14) - pm_p(_x, _y)) < 1e-12

say('\n(3) Pitman–Morgan 检验（双侧 α=0.05）的功效：蒙特卡洛 20000 次（二元正态，种子 20261013）；括号内为 Fisher z 近似')
for rho in (0.0, 0.5):
    for n in NS:
        cells = []
        for lam in (2, 4, 7, 10, 48.4):
            cells.append('λ=%g %.2f（%.2f）' % (lam, mc_power(n, lam, rho), fisher_power(n, lam, rho)))
        say('  ρ=%.1f n=%2d：' % (rho, n) + '；'.join(cells))
say('  （λ = 48.4 是 CSI300 普通 / 对齐 行业图比较的差值方差之比，#55）')

say('\n    80% 功效所需的最小方差比 λ*（Fisher z 近似反解；模拟功效核对）')
for rho in (0.0, 0.5):
    for n in NS:
        lam = optimize.brentq(lambda l: fisher_power(n, l, rho) - 0.8, 1.0001, 1e4)
        say('  ρ=%.1f n=%2d：λ* = %.2f（SD 之比 %.2f）；该 λ 下模拟功效 %.3f' % (rho, n, lam, math.sqrt(lam), mc_power(n, lam, rho)))
OUT.close()
