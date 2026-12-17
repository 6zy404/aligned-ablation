"""第三份审阅意见 05：时间维度推断（2026-10-10）。
目的：把核查者的临时脚本（内部复核记录、p05_year.py、c05_days.py、c05_ens.py，均为 619 天）
合并为落盘脚本，在发布方定义的测试段 2020-07-01..2022-12-30（611 天，10 个完整季度）上重算。两组对比：
  对齐比较 aligned：graph_gat_si − base（真实图_si − MASTER）
  匹配对照 matched：graph_gat − graph_gat_rand（真实图 − 打乱图，置换种子 42）
CSI300、CSI800 两池分别给出：
  一、季度：逐季的种子平均差值与为正的种子数；以季度为样本的均值、SD、为正季度数、单样本 t 检验 p；
      按天数加权的 WLS p（附：按季度聚类的 CR1 p）。
  二、逐日：种子平均逐日差值的 Newey-West（Bartlett）HAC p，lag 5/10/20/60，正态参照与 Kiefer-Vogelsang
      固定 b 临界值（附：iid 正态、T=611 模拟的固定 b 临界值与 p 值，R=2,000,000，附模拟误差；逐格比较 KV 与模拟的结论，
      不一致的格子单独列出并给出与模拟误差的比值）；lag 1–5 标准样本自相关
      （statsmodels 定义 Σ(x_t−m)(x_{t+k}−m)/Σ(x_t−m)²；旧口径「滞后段 Pearson 相关」并列作参照）；
      16 模型集成逐日差值的 DM-HAC p（同样的 lag）；对种子平均逐日差值做循环块与移动块自助法
      （L=5/10/20/60，B=1,000,000，固定随机种子，按块和向量化）的均值 95% 区间（附下界的模拟误差）。
  三、季度 t 检验的功效：观测季度 SD、n=10、双侧 5%、精确非中心 t，分别对参照效应 +0.0025 与 611 天实测效应
      （逐种子全窗口均值：对齐 +0.00292/+0.00330，匹配 +0.00292/+0.00308）给出功效、80% 功效所需的效应倍数与季度数。
  四、年度表核对：2020（7 月 1 日–12 月 31 日）、2021、2022 逐种子差值的均值、为正种子数、t p
      （与 paper_robust 在 611 天上的年度表同一算法；用 w611/ens_*_preds.npz 按 paper_robust 的算法再算一遍核对）。
  五、两池嵌套：每天 CSI300 占 CSI800 截面的比例；两池种子平均逐日差值的相关系数。
  六、台账 #21 旁注「约 0.6」：同一配置两两种子逐日 RankIC 差值的一阶自相关均值
      （w611/backup_server/daily_ic，7 个配置，每个配置 120 对；另给 IC 的合计作补充）。
  另起一块（标明 619 天，只供脚注）：619 天、11 个季度（含 8 天的 2020Q2）的季度检验与功效，
      并断言对齐比较复现台账 #42 / #47(b) 的原值；619 天种子平均逐日差值的 HAC p 与 16 模型集成逐日 DM-HAC p
      （lag 5/10/20/60，正态参照与 KV 临界值；本脚本重算，并断言对齐比较 lag 5 复现 ens_si_output.txt）；
      另附 619 天的第六项（原 backup_server/daily_ic）。
  2026-10-10 修订（独立核查意见）：固定 b 模拟 R 20000→2,000,000（FFT 求自协方差）；KV 与模拟结论不一致的格子及临界格由计算列出；块自助 B 9999→1,000,000（按块和向量化）；
      功效加算 611 天实测效应；自相关改报标准定义；619 块重算 HAC 与集成 DM-HAC，不再引用台账值。
  若 w611/robust_subperiod.csv 已存在（paper_robust 在 611 天上的输出），逐格打印对照。
输入：preds/{U}_{tag}.npz、preds/{U}_{tag}_daily.csv（规范预测库，619 天；本脚本按日期 >= 2020-07-01 截成 611 天）；
      w611/backup_server/results_*/{tag}_{seed}.csv（611 天逐种子 RankIC，核对用）；
      w611/ens_compare{,_csi800}_preds.npz、w611/ens_si{,_csi800}_preds.npz（paper_robust 在 611 天上的输入，核对用）；
      w611/backup_server/daily_ic/{U}_{cfg}.csv（第六项）。
窗口：默认 611 天；619 天只出现在单独标注的脚注块。
输出：r3_out/time_output.txt；r3_out/time_quarters.csv（逐季明细，611 与 619）；r3_out/time_summary.csv（全部汇总数字，长表）。
用法：在 MASTER/ 下运行 python r3_time.py（只用 CPU，约数分钟）。"""
import itertools, os, sys
import numpy as np, pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8', errors='replace')   # Windows 控制台默认 gbk，打印「−」会报错
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
os.makedirs('r3_out', exist_ok=True)
out = open('r3_out/time_output.txt', 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()


START, END, N611, N619 = '2020-07-01', '2022-12-30', 611, 619
UNIS = ('csi300', 'csi800')
CON = {'aligned': ('graph_gat_si', 'base'), 'matched': ('graph_gat', 'graph_gat_rand')}
CON_NAME = {'aligned': '对齐比较 graph_gat_si − base', 'matched': '匹配对照 graph_gat − graph_gat_rand'}
NPZ_KEY = {'base': ('ens_compare', 'base'), 'graph_gat': ('ens_compare', 'real'),
           'graph_gat_rand': ('ens_compare', 'rand'), 'graph_gat_si': ('ens_si', 'real_si')}
LAGS = (5, 10, 20, 60)
# 2026-10-10：B 由 9999 提到 1,000,000（核查：B=9999 时区间端点的模拟误差约 4e-5，与几个决定「含 0」的下界同量级）
B_BOOT, SEED = 1000000, 20261010
BOOT_CHUNK = 50000                   # 自助法分块（每块的起点矩阵约 50000×123 个整数），限制内存
# 2026-10-10：固定 b 模拟次数由 20000 提到 2,000,000（核查：R=20000 时 97.5% 分位的模拟误差约 0.015，与 KV 和模拟之差同量级；
# R=400000 时仍有 0.003–0.004，7 个随机种子之间 L=5 分位在 1.982–1.991 之间，个别临界格的结论随种子变，故再放大 5 倍）
R_FIXB, FB_CHUNK = 2000000, 5000
DELTA = 0.0025                       # 功效计算的参照效应（论文原文的全窗口效应量级，619 天）
# 2026-10-10：611 天实测效应（逐种子全窗口均值，取 5 位小数核对），功效另按实测效应算一遍
OBS_EFFECT = {('csi300', 'aligned'): 0.00292, ('csi800', 'aligned'): 0.00330,
              ('csi300', 'matched'): 0.00292, ('csi800', 'matched'): 0.00308}
DAILY_CFGS = ('base', 'gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221')
summ, qrows = [], []


def rec(window, U, contrast, section, item, value, L=''):
    summ.append(dict(window=window, universe=U, contrast=contrast, section=section, item=item, L=L, value=value))


def res611_path(U, tag, s):
    sub = {'base': 'results_' + U, 'graph_gat': 'results_B' if U == 'csi300' else 'results_B800',
           'graph_gat_rand': 'results_B' if U == 'csi300' else 'results_B800',
           'graph_gat_si': 'results_SI' + U[3:]}[tag]
    return 'w611/backup_server/%s/%s_%d.csv' % (sub, tag, s)


# ---------------- 统计工具（与核查者脚本同一写法） ----------------
def nw_t(d, L):
    """Newey-West（Bartlett 权重 1 − l/(L+1)）t 统计量与标准误；L=0 即朴素 t（方差用 1/T）。"""
    T = len(d); e = d - d.mean()
    lrv = e @ e / T + 2 * sum((1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T for l in range(1, L + 1))
    se = np.sqrt(lrv / T)
    return d.mean() / se, se


def nw_t_mat(X, lags):
    """同上，对矩阵每一行（模拟用），一次给出各 lag 的 t。"""
    T = X.shape[1]; m = X.mean(1); e = X - m[:, None]; mx = max(lags)
    G = np.empty((X.shape[0], mx + 1)); G[:, 0] = (e * e).sum(1) / T
    for l in range(1, mx + 1):
        G[:, l] = (e[:, l:] * e[:, :-l]).sum(1) / T
    res = {}
    for L in lags:
        w = 1 - np.arange(1, L + 1) / (L + 1)
        res[L] = m / np.sqrt((G[:, 0] + 2 * (G[:, 1:L + 1] * w).sum(1)) / T)
    return res


def nw_t_mat_fft(X, lags):
    """2026-10-10：同 nw_t_mat，但 0..max(lags) 阶自协方差用 FFT 一次求出（补零长度 >= T+maxlag，无循环混叠），
    供大 R 的固定 b 模拟用；首块与 nw_t_mat 逐元素核对。"""
    T = X.shape[1]; m = X.mean(1); e = X - m[:, None]; mx = max(lags)
    nfft = 1 << int(np.ceil(np.log2(T + mx + 1)))
    F = np.fft.rfft(e, nfft, axis=1)
    G = np.fft.irfft(F * np.conj(F), nfft, axis=1)[:, :mx + 1] / T
    res = {}
    for L in lags:
        w = 1 - np.arange(1, L + 1) / (L + 1)
        res[L] = m / np.sqrt((G[:, 0] + 2 * (G[:, 1:L + 1] * w).sum(1)) / T)
    return res


def kv_cv(b):
    """Kiefer-Vogelsang (2005) Bartlett 核、双侧 5%（97.5% 分位）固定 b 临界值多项式。"""
    return 1.9600 + 2.9694 * b + 0.4160 * b ** 2 - 0.5324 * b ** 3


def block_boot(d, L, B, rng, circular):
    """块自助法（逐元素取下标的原写法，2026-10-10 起只作 block_boot_fast 的核对参照）：返回 B 个重抽样均值。
    移动块起点 ∈ [0, T−L]；循环块起点 ∈ [0, T−1]，尾部接回开头；拼接后截到 T 个（只截最后一块）。"""
    T = len(d); nb = int(np.ceil(T / L))
    if circular:
        dd = np.r_[d, d[:L - 1]]; starts = rng.integers(0, T, size=(B, nb))
    else:
        dd = d; starts = rng.integers(0, T - L + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :T]
    return dd[idx].mean(1)


def block_sums(d, L, circular):
    """2026-10-10：每个可选起点的整块和 full[s] = Σ x[s:s+L] 与末块部分和 part[s] = Σ x[s:s+r]，
    r = T − (nb−1)L 为最后一块截断后的长度；返回 (full, part, 起点个数)。"""
    T = len(d); nb = -(-T // L); r = T - (nb - 1) * L
    ext = np.r_[d, d[:L - 1]] if circular else d
    hi = T if circular else T - L + 1
    sw = np.lib.stride_tricks.sliding_window_view
    full = sw(ext, L).sum(1)[:hi]; part = sw(ext, r).sum(1)[:hi]
    assert len(full) == hi and len(part) == hi
    return full, part, hi


def block_boot_fast(d, L, B, rng, circular, chunk=BOOT_CHUNK):
    """2026-10-10：与 block_boot 同一重抽样（同样的起点抽法），但每次重抽样只对 nb 个块和求和（O(nb) 而非 O(T)），
    按 chunk 分块抽起点以限制内存；chunk >= B 时与 block_boot 抽到的起点完全相同（用于核对）。"""
    T = len(d); nb = -(-T // L); full, part, hi = block_sums(d, L, circular)
    out = np.empty(B)
    for s in range(0, B, chunk):
        n = min(chunk, B - s)
        st = rng.integers(0, hi, size=(n, nb))
        out[s:s + n] = (full[st[:, :-1]].sum(1) + part[st[:, -1]]) / T
    return out


def acf(d, k):
    """2026-10-10：标准样本自相关（statsmodels acf 的定义）：Σ_t (x_t−m)(x_{t+k}−m) / Σ_t (x_t−m)²，m 为全样本均值。"""
    e = d - d.mean()
    return float(e[k:] @ e[:-k] / (e @ e))


def acf_lagcorr(d, k):
    """旧口径（2026-10-10 前本脚本所用）：滞后段 x[k:] 与 x[:-k] 的 Pearson 相关，各段用各自的均值与方差。只作参照。"""
    return float(np.corrcoef(d[k:], d[:-k])[0, 1])


def power(delta, sd, n):
    df = n - 1; nc = delta / (sd / np.sqrt(n)); tc = stats.t.ppf(0.975, df)
    lt = stats.nct.cdf(-tc, df, nc)
    if np.isnan(lt):
        # 2026-10-10：scipy 1.17.1 的 nct.cdf 左尾在部分 (df, nc) 上返回 NaN（与输入末位有关）；
        # nc > 5 时左尾 < P(Z < −5) ≈ 3e-7，取 0。nc 不大时出现 NaN 则报错，不静默。
        assert nc > 5, ('nct.cdf 返回 NaN', df, nc)
        lt = 0.0
    pw = stats.nct.sf(tc, df, nc) + lt
    assert not np.isnan(pw), ('nct.sf 返回 NaN', df, nc)
    return pw


def n_for(delta, sd, target=0.8):
    n = 3
    while power(delta, sd, n) < target:
        n += 1
    return n


def d_for(sd, n, target=0.8):
    lo, hi = 0.0, 0.2
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power(mid, sd, n) < target else (lo, mid)
    return hi


def quarter_test(Dm, dts):
    """Dm [种子, 天]；返回逐季明细与以季度为样本的等权 t、按天数加权 WLS / CR1。"""
    q = dts.to_period('Q'); qs = sorted(set(q))
    nq = np.array([(q == k).sum() for k in qs])
    xs = [Dm[:, np.asarray(q == k)].mean(1) for k in qs]          # 每季每个种子的均值
    xq = np.array([x.mean() for x in xs]); pos_seed = [int((x > 0).sum()) for x in xs]
    Q = len(xq); w = nq / nq.sum(); m = (w * xq).sum()
    se_wls = np.sqrt((w * (xq - m) ** 2).sum() / (Q - 1))           # WLS：Var(x_q) = s² / n_q
    se_cr = np.sqrt(((w * (xq - m)) ** 2).sum() * Q / (Q - 1))      # 以季度为聚类的 CR1
    return dict(qs=[str(k) for k in qs], nq=nq, xq=xq, pos_seed=pos_seed, Q=Q,
                mean=xq.mean(), sd=xq.std(ddof=1), pos=int((xq > 0).sum()), p=stats.ttest_1samp(xq, 0).pvalue,
                wmean=m, se_wls=se_wls, p_wls=2 * stats.t.sf(abs(m / se_wls), Q - 1),
                se_cr1=se_cr, p_cr1=2 * stats.t.sf(abs(m / se_cr), Q - 1))


def print_quarters(r, window, U, c, S):
    say('  %-8s %5s %14s %10s' % ('季度', '天数', '种子平均差值', '为正种子'))
    for k, n, x, ps in zip(r['qs'], r['nq'], r['xq'], r['pos_seed']):
        say('  %-8s %5d %+14.5f %7d/%d' % (k, n, x, ps, S))
        qrows.append(dict(window=window, universe=U, contrast=c, quarter=k, n_days=int(n), mean_diff=x,
                          seeds_pos=ps, n_seeds=S))
    say('  以季度为样本（等权，%d 个季度）：均值 %+.5f，SD %.5f，为正 %d/%d，t p=%#.2g' % (
        r['Q'], r['mean'], r['sd'], r['pos'], r['Q'], r['p']))
    say('  按天数加权（WLS，df=%d）：均值 %+.5f，SE %.5f，p=%#.2g；按季度聚类 CR1：SE %.5f，p=%#.2g' % (
        r['Q'] - 1, r['wmean'], r['se_wls'], r['p_wls'], r['se_cr1'], r['p_cr1']))
    for k in ('mean', 'sd', 'pos', 'p', 'wmean', 'p_wls', 'p_cr1'):
        rec(window, U, c, 'quarter', k, float(r[k]))
    rec(window, U, c, 'quarter', 'n_quarters', r['Q'])


def print_power(sd, n, window, U, c, tag='', delta=DELTA, sfx=None):
    """2026-10-10：目标效应 delta 可选（默认参照 +0.0025；611 天另按实测效应调用，sfx='_obs'）；效应倍数改为两位小数。"""
    pw = power(delta, sd, n); dd = d_for(sd, n); nn = n_for(delta, sd)
    say('  功效%s（n=%d，季度 SD %.5f，双侧 5%%，精确非中心 t）：检出 %+.5f 的功效 %.3f；80%% 功效所需效应 %.5f（为该效应的 %.2f 倍）；'
        '所需季度数 %d（%.1f 倍）' % (tag, n, sd, delta, pw, dd, dd / delta, nn, nn / n))
    if sfx is None:
        sfx = '_rounded_sd' if tag else ''
    rec(window, U, c, 'power', 'delta' + sfx, float(delta))
    rec(window, U, c, 'power', 'power' + sfx, float(pw)); rec(window, U, c, 'power', 'delta80' + sfx, float(dd))
    rec(window, U, c, 'power', 'delta80_multiple' + sfx, float(dd / delta))
    rec(window, U, c, 'power', 'n80' + sfx, nn); rec(window, U, c, 'power', 'n80_multiple' + sfx, float(nn / n))
    return pw, dd, nn


def ric_days(p, labels, days):
    """逐日 RankIC（与 paper_robust / 核查者脚本相同：标签非缺失的股票上 rankdata 后求 Pearson 相关）。"""
    r = np.empty(len(days))
    for i, (a, b) in enumerate(days):
        y = labels[a:b]; v = ~np.isnan(y)
        r[i] = np.corrcoef(stats.rankdata(p[a:b][v]), stats.rankdata(y[v]))[0, 1]
    return r


# ---------------- 读入：规范预测库（619 天）→ 按日期截成 611 天 ----------------
DATA = {}
for U in UNIS:
    z0 = None; ric, ensr = {}, {}
    for tag in ('base', 'graph_gat', 'graph_gat_rand', 'graph_gat_si'):
        z = np.load('preds/%s_%s.npz' % (U, tag))
        dates, cut = z['dates'], z['cut']
        assert len(dates) == N619 and dates[0] == '2020-06-17' and dates[8] == START and dates[-1] == END, (U, tag)
        assert list(z['seeds']) == list(range(16)), (U, tag, z['seeds'])
        if z0 is None:
            z0 = dict(dates=dates, cut=cut, labels=z['labels'], inst=z['inst'])
        else:
            assert np.array_equal(cut, z0['cut']) and np.array_equal(z['inst'], z0['inst'])
            assert np.array_equal(np.isnan(z['labels']), np.isnan(z0['labels']))
            assert np.allclose(z['labels'], z0['labels'], equal_nan=True, rtol=0, atol=0)
        dl = pd.read_csv('preds/%s_%s_daily.csv' % (U, tag))
        m = dl.pivot(index='seed', columns='date', values='RIC')
        assert list(m.columns) == list(dates) and list(m.index) == list(range(16)) and not m.isna().any().any()
        ric[tag] = m.values                                            # [16, 619]，calc_ic（pandas spearman）
        days = list(zip(cut[:-1], cut[1:]))
        P = z['preds']
        # 用预测重算逐种子逐日 RankIC，核对逐日表
        chk = np.array([ric_days(P[s], z0['labels'], days) for s in range(16)])
        mx = np.abs(chk - ric[tag]).max()
        assert mx < 1e-6, (U, tag, mx)
        # 16 模型集成（预测取平均）。按 float64 求平均：ens_compare / ens_si 的 npz 存的是 float64，
        # 用 float32 平均会让少数近似并列的股票换序，逐日差值最多差 5e-5
        ensr[tag] = ric_days(P.astype(np.float64).mean(0), z0['labels'], days)
        say('%s %-15s 逐日表与预测重算的逐日 RankIC 最大差 %.1e' % (U, tag, mx))
    keep = np.asarray(z0['dates'] >= START)
    d611 = z0['dates'][keep]
    assert keep.sum() == N611 and d611[0] == START and d611[-1] == END and keep[:8].sum() == 0
    # 611 天逐种子 RankIC 与 w611 结果文件（build_w611 重算）核对
    for tag in ric:
        r611 = ric[tag][:, keep].mean(1)
        recd = np.array([float(pd.read_csv(res611_path(U, tag, s)).RankIC.iloc[0]) for s in range(16)])
        mx = np.abs(r611 - recd).max()
        assert mx < 1e-6, (U, tag, mx)
        say('%s %-15s 611 天逐种子 RankIC 与 w611 结果文件最大差 %.1e（均值 %.5f）' % (U, tag, mx, r611.mean()))
    DATA[U] = dict(z0=z0, keep=keep, ric=ric, ensr=ensr)

# ---------------- 固定 b 参照分布（iid 正态，T=611，模拟） ----------------
# 2026-10-10：R 由 20000 提到 2,000,000；自协方差改用 FFT（首块与逐 lag 循环写法核对）；同一 SEED、同样每块 5000 行，
# 前 20000 次与旧版逐位相同。临界值的模拟误差用 20 个交错子样本分位数的标准差 / √20 估计。
rng_fb = np.random.default_rng(SEED)
TS = {L: [] for L in LAGS}
for i in range(R_FIXB // FB_CHUNK):
    X = rng_fb.standard_normal((FB_CHUNK, N611))
    res = nw_t_mat_fft(X, LAGS)
    if i == 0:
        ref = nw_t_mat(X[:500], LAGS)
        mx = max(float(np.abs(res[L][:500] - ref[L]).max()) for L in LAGS)
        assert mx < 1e-9, ('FFT 自协方差与逐 lag 循环不一致', mx)
    for L, t in res.items():
        TS[L].append(np.abs(t))
TS = {L: np.concatenate(v) for L, v in TS.items()}
assert all(len(v) == R_FIXB for v in TS.values())
QSIM = {L: float(np.quantile(TS[L], 0.95)) for L in LAGS}
QSE = {L: float(np.std([np.quantile(TS[L][j::20], 0.95) for j in range(20)], ddof=1) / np.sqrt(20)) for L in LAGS}
say('\n固定 b 参照（Bartlett，T=%d，b=(L+1)/T；iid 正态模拟 %d 次；FFT 与逐 lag 循环首块最大差 %.1e）' % (N611, R_FIXB, mx))
for L in LAGS:
    b = (L + 1) / N611
    say('  L=%2d b=%.4f  KV 多项式 5%% 临界值 %.3f  模拟 |t| 的 97.5%% 分位 %.3f（模拟误差 %.3f）  模拟 − KV = %+.3f（%.1f 个模拟误差）' % (
        L, b, kv_cv(b), QSIM[L], QSE[L], QSIM[L] - kv_cv(b), (QSIM[L] - kv_cv(b)) / QSE[L]))
    rec('611', 'sim', '', 'fixedb', 'kv_cv', float(kv_cv(b)), L); rec('611', 'sim', '', 'fixedb', 'sim_cv', QSIM[L], L)
    rec('611', 'sim', '', 'fixedb', 'sim_cv_mcse', QSE[L], L)
    assert abs(QSIM[L] - kv_cv(b)) < 0.05, (L, QSIM[L], kv_cv(b))
DISAGREE = []                          # 2026-10-10：KV 与模拟固定 b 结论不一致的格子（由本次计算决定，不预设）
NEAR = []                              # 2026-10-10：|t| 与模拟临界值之差在 2 个模拟误差以内的临界格（无论结论是否一致）


def hac_rows(x, label, window, U, c, series, sim=True):
    """2026-10-10：加模拟临界值的结论列，KV 与模拟结论不一致时标出 |t| − 模拟临界值及其与模拟误差之比；
    sim=False（619 天）时只给正态 p 与 KV 临界值（模拟分布是 T=611 的）。"""
    say('  %s：T=%d，均值 %+.5f' % (label, len(x), x.mean()))
    t0, se0 = nw_t(x, 0)
    say('    朴素（L=0，参照）：SE %.5f |t|=%.2f p=%#.2g' % (se0, abs(t0), 2 * stats.norm.sf(abs(t0))))
    rec(window, U, c, series, 'mean', float(x.mean())); rec(window, U, c, series, 'p_naive', float(2 * stats.norm.sf(abs(t0))), 0)
    if sim:
        assert len(x) == N611
        say('    %4s %8s %6s %10s %8s %8s %6s %8s %6s %12s' % ('lag', 'SE', '|t|', '正态 p', 'b', 'KV 临界', 'KV5%', '模拟临界', '模拟5%', '模拟固定b p'))
    else:
        say('    %4s %8s %6s %10s %8s %8s %6s' % ('lag', 'SE', '|t|', '正态 p', 'b', 'KV 临界', 'KV5%'))
    for L in LAGS:
        t, se = nw_t(x, L); b = (L + 1) / len(x); cv = kv_cv(b)
        pn = 2 * stats.norm.sf(abs(t)); kv_rej = abs(t) > cv
        rec(window, U, c, series, 'hac_se', float(se), L); rec(window, U, c, series, 'hac_abs_t', float(abs(t)), L)
        rec(window, U, c, series, 'hac_p_normal', float(pn), L); rec(window, U, c, series, 'kv_cv', float(cv), L)
        rec(window, U, c, series, 'fixedb_reject_5pct', int(kv_rej), L)
        if not sim:
            say('    %4d %8.5f %6.3f %#10.2g %8.4f %8.3f %6s' % (L, se, abs(t), pn, b, cv, '显著' if kv_rej else '不显著'))
            continue
        pfb = float(np.mean(TS[L] >= abs(t))); sim_rej = abs(t) > QSIM[L]
        flag = ''; z = (abs(t) - QSIM[L]) / QSE[L]
        cell = dict(U=U, c=c, series=series, L=L, t=abs(t), kv=cv, sim=QSIM[L], z=z, pfb=pfb)
        if kv_rej != sim_rej:
            flag = '  ← KV/模拟结论不一致：|t|−模拟临界 %+.4f（%.1f 个模拟误差）' % (abs(t) - QSIM[L], z)
            DISAGREE.append(cell)
        if abs(z) < 2:
            flag += '  ← 临界格：|t| 距模拟临界 %.1f 个模拟误差' % z
            NEAR.append(cell)
        say('    %4d %8.5f %6.3f %#10.2g %8.4f %8.3f %6s %8.3f %6s %#12.2g%s' % (
            L, se, abs(t), pn, b, cv, '显著' if kv_rej else '不显著', QSIM[L], '显著' if sim_rej else '不显著', pfb, flag))
        rec(window, U, c, series, 'fixedb_p_sim', pfb, L); rec(window, U, c, series, 'fixedb_sim_reject_5pct', int(sim_rej), L)


# =====================================================================
say('\n' + '=' * 30 + ' 611 天（2020-07-01..2022-12-30，主口径）' + '=' * 30)
DM611, D611 = {}, {}
for U in UNIS:
    G = DATA[U]; keep = G['keep']; z0 = G['z0']
    dts = pd.DatetimeIndex(pd.to_datetime(z0['dates'][keep]))
    for ci, (c, (ga, gb)) in enumerate(CON.items()):
        Dm = G['ric'][ga][:, keep] - G['ric'][gb][:, keep]           # [16, 611]
        assert Dm.shape == (16, N611) and not np.isnan(Dm).any()
        DM611[U, c] = Dm
        d = Dm.mean(0); D611[U, c] = pd.Series(d, index=dts)
        sm = Dm.mean(1)
        say('\n==================== %s ｜ %s ====================' % (U, CON_NAME[c]))
        say('全窗口逐种子差值（种子层面，参照）：均值 %+.5f，为正 %d/16，t p=%#.2g' % (sm.mean(), (sm > 0).sum(), stats.ttest_1samp(sm, 0).pvalue))
        rec('611', U, c, 'seed', 'mean', float(sm.mean())); rec('611', U, c, 'seed', 'pos', int((sm > 0).sum()))
        rec('611', U, c, 'seed', 'p', float(stats.ttest_1samp(sm, 0).pvalue))

        say('\n--- 一、季度 ---')
        r = quarter_test(Dm, dts)
        assert r['Q'] == 10 and r['qs'][0] == '2020Q3' and r['qs'][-1] == '2022Q4', r['qs']
        print_quarters(r, '611', U, c, 16)

        say('\n--- 二、逐日 ---')
        # 2026-10-10：改报标准样本自相关（statsmodels 定义），旧口径（滞后段 Pearson 相关）并列作参照
        say('  种子平均逐日差值 lag 1–5 自相关（标准样本 ACF，Σ(x_t−m)(x_{t+k}−m)/Σ(x_t−m)²）：%s' % ' '.join('%.2f' % acf(d, k) for k in range(1, 6)))
        say('    （旧口径：滞后段 Pearson 相关，只作参照：%s）' % ' '.join('%.2f' % acf_lagcorr(d, k) for k in range(1, 6)))
        for k in range(1, 6):
            rec('611', U, c, 'seedavg', 'acf', acf(d, k), k); rec('611', U, c, 'seedavg', 'acf_lagcorr', acf_lagcorr(d, k), k)
        hac_rows(d, '种子平均逐日差值 HAC', '611', U, c, 'seedavg')
        E = G['ensr'][ga][keep] - G['ensr'][gb][keep]
        hac_rows(E, '16 模型集成逐日差值 DM-HAC', '611', U, c, 'ens16')
        # 2026-10-10：B=1,000,000，按块和向量化（block_boot_fast）；先在 B=2000 上与逐元素写法 block_boot 核对（同一起点）
        for L in LAGS:
            for circ in (False, True):
                a1 = block_boot(d, L, 2000, np.random.default_rng([SEED, 99, L, int(circ)]), circ)
                a2 = block_boot_fast(d, L, 2000, np.random.default_rng([SEED, 99, L, int(circ)]), circ, chunk=2000)
                assert np.abs(a1 - a2).max() < 1e-12, ('块和写法与逐元素写法不一致', U, c, L, circ, np.abs(a1 - a2).max())
        say('  块自助法（种子平均逐日差值的均值；B=%d；p = 自助均值偏离其中心 >= |观测均值| 的比例；'
            '块和写法已在 B=2000 上与逐元素写法逐个核对；下界模拟误差 = 20 个交错子样本 2.5%% 分位的标准差 / √20）' % B_BOOT)
        rng = np.random.default_rng([SEED, UNIS.index(U), ci])        # 每个（池，对比）一个固定随机流
        say('    %4s  %-44s  %-44s' % ('L', '移动块 95% 区间 / SE / p / 下界模拟误差', '循环块 95% 区间 / SE / p / 下界模拟误差'))
        for L in LAGS:
            cells = []
            for kind, circ in (('mbb', False), ('cbb', True)):
                bm = block_boot_fast(d, L, B_BOOT, rng, circ)
                lo, hi = np.quantile(bm, [0.025, 0.975]); se = bm.std(ddof=1)
                lo_mc = float(np.std([np.quantile(bm[j::20], 0.025) for j in range(20)], ddof=1) / np.sqrt(20))
                p = float(np.mean(np.abs(bm - bm.mean()) >= abs(d.mean())))
                cells.append('[%+.5f, %+.5f] %.5f p=%#.2g %.0e%s' % (lo, hi, se, p, lo_mc, '' if lo > 0 or hi < 0 else ' 含0'))
                for k, v in (('lo', lo), ('hi', hi), ('se', se), ('p', p), ('excl0', int(lo > 0 or hi < 0)), ('lo_mcse', lo_mc)):
                    rec('611', U, c, kind, k, float(v), L)
            say('    %4d  %-44s  %-44s' % (L, cells[0], cells[1]))

        say('\n--- 三、季度 t 检验的功效 ---')
        print_power(r['sd'], r['Q'], '611', U, c, tag='（参照效应）', sfx='')
        # 2026-10-10：另按 611 天实测效应（逐种子全窗口均值 = 按天加权均值）计算；断言其 5 位小数与 OBS_EFFECT 一致
        obs = float(sm.mean())
        assert abs(round(obs, 5) - OBS_EFFECT[U, c]) < 1e-9 and abs(obs - r['wmean']) < 1e-12, (U, c, obs, r['wmean'])
        print_power(r['sd'], r['Q'], '611', U, c, tag='（611 天实测效应）', delta=obs, sfx='_obs')

        say('\n--- 四、年度（逐种子差值）---')
        say('  %-22s %5s %12s %12s %10s %8s %8s' % ('年度', '天数', 'RankIC ' + gb, 'RankIC ' + ga, '差值', '为正', 't p'))
        for y in (2020, 2021, 2022):
            sel = np.asarray(dts.year == y)
            xa, xb = G['ric'][ga][:, keep][:, sel].mean(1), G['ric'][gb][:, keep][:, sel].mean(1)
            x = Dm[:, sel].mean(1); p = stats.ttest_1samp(x, 0).pvalue
            lab = '2020（07-01..12-31）' if y == 2020 else str(y)
            say('  %-22s %5d %12.5f %12.5f %+10.5f %5d/16 %#8.2g' % (lab, sel.sum(), xb.mean(), xa.mean(), x.mean(), (x > 0).sum(), p))
            for k, v in (('days', int(sel.sum())), ('ric_' + gb, float(xb.mean())), ('ric_' + ga, float(xa.mean())),
                         ('mean', float(x.mean())), ('pos', int((x > 0).sum())), ('p', float(p))):
                rec('611', U, c, 'year%d' % y, k, v)

# 2026-10-10：KV 多项式与 T=611 模拟固定 b 的结论比较（全部 2 池 × 2 对比 × 2 序列 × 4 lag = 32 格）
say('\n--- KV 多项式与模拟固定 b（T=%d，R=%d）的 5%% 结论比较：32 格中不一致 %d 格 ---' % (N611, R_FIXB, len(DISAGREE)))
for x in DISAGREE:
    say('  %s %-8s %-8s L=%2d：|t|=%.4f，KV 临界 %.4f（%s），模拟临界 %.4f（%s），模拟 p=%.4f；|t|−模拟临界为 %.1f 个模拟误差%s' % (
        x['U'], x['c'], x['series'], x['L'], x['t'], x['kv'], '显著' if x['t'] > x['kv'] else '不显著',
        x['sim'], '显著' if x['t'] > x['sim'] else '不显著', x['pfb'], x['z'],
        '（在 2 个模拟误差以内：临界格，不据此下结论）' if abs(x['z']) < 2 else '（超出 2 个模拟误差）'))
say('  另：|t| 与模拟临界值之差在 2 个模拟误差以内的临界格 %d 格（结论取决于模拟抽样，不应单独引用）：' % len(NEAR))
for x in NEAR:
    say('  %s %-8s %-8s L=%2d：|t|=%.4f，KV 临界 %.4f（%s），模拟临界 %.4f（%s），模拟 p=%.4f，%.1f 个模拟误差' % (
        x['U'], x['c'], x['series'], x['L'], x['t'], x['kv'], '显著' if x['t'] > x['kv'] else '不显著',
        x['sim'], '显著' if x['t'] > x['sim'] else '不显著', x['pfb'], x['z']))
rec('611', 'all', '', 'fixedb', 'n_disagree', len(DISAGREE))
rec('611', 'all', '', 'fixedb', 'n_disagree_beyond_2mcse', sum(abs(x['z']) >= 2 for x in DISAGREE))
rec('611', 'all', '', 'fixedb', 'n_near_2mcse', len(NEAR))

# ---------------- 年度表与集成：按 paper_robust / ens_si 的输入（w611/ens_*_preds.npz）再算一遍 ----------------
say('\n--- 核对：用 w611/ens_*_preds.npz（paper_robust、ens_si 在 611 天上的输入）按其算法重算 ---')
for U in UNIS:
    SUF = '' if U == 'csi300' else '_' + U
    zz = {f: np.load('w611/%s%s_preds.npz' % (f, SUF)) for f in ('ens_compare', 'ens_si')}
    labn, cut, dd = zz['ens_compare']['labels'], zz['ens_compare']['cut'], zz['ens_compare']['dates']
    assert np.array_equal(cut, zz['ens_si']['cut']) and len(dd) == N611 and dd[0] == START and dd[-1] == END
    G = DATA[U]; c8 = G['z0']['cut'][8]
    assert c8 == {'csi300': 2400, 'csi800': 6400}[U]
    assert np.array_equal(cut, G['z0']['cut'][8:] - c8) and np.array_equal(zz['ens_compare']['inst'], G['z0']['inst'][c8:])
    assert np.allclose(labn, G['z0']['labels'][c8:], equal_nan=True, rtol=0, atol=0)
    days = list(zip(cut[:-1], cut[1:])); yr = pd.DatetimeIndex(pd.to_datetime(dd)).year
    R = {t: np.array([ric_days(zz[f][k][s], labn, days) for s in range(16)]) for t, (f, k) in NPZ_KEY.items()}
    for c, (ga, gb) in CON.items():
        Dn = R[ga] - R[gb]
        mx_day = np.abs(Dn - DM611[U, c]).max()
        mx_yr = max(np.abs(Dn[:, yr == y].mean(1) - DM611[U, c][:, yr == y].mean(1)).max() for y in (2020, 2021, 2022))
        En = (ric_days(zz[NPZ_KEY[ga][0]][NPZ_KEY[ga][1]].mean(0), labn, days)
              - ric_days(zz[NPZ_KEY[gb][0]][NPZ_KEY[gb][1]].mean(0), labn, days))
        E = G['ensr'][ga][G['keep']] - G['ensr'][gb][G['keep']]
        say('  %s %-8s 逐种子逐日差值最大差 %.1e，逐种子年度均值最大差 %.1e；集成逐日差值最大差 %.1e（npz 集成 lag5 DM-HAC p=%#.2g）' % (
            U, c, mx_day, mx_yr, np.abs(En - E).max(), 2 * stats.norm.sf(abs(nw_t(En, 5)[0]))))
        assert mx_day < 1e-6 and mx_yr < 1e-6 and np.abs(En - E).max() < 1e-6, (U, c, mx_day, mx_yr, np.abs(En - E).max())
p_sub = 'w611/robust_subperiod.csv'
if os.path.exists(p_sub):
    rs = pd.read_csv(p_sub)
    for _, row in rs.iterrows():
        mine = [s for s in summ if s['window'] == '611' and s['universe'] == row.universe and s['contrast'] == 'aligned'
                and s['section'] == 'year%d' % row.year]
        mv = {s['item']: s['value'] for s in mine}
        say('  w611/robust_subperiod.csv %s %d：天数 %d / %d，差值 %+.5f / %+.5f，p %#.2g / %#.2g（paper_robust / 本脚本）' % (
            row.universe, row.year, row.days, mv['days'], row.d_ric, mv['mean'], row.d_ric_p, mv['p']))
else:
    say('  （w611/robust_subperiod.csv 尚不存在：paper_robust 还没在 611 天上跑过，年度表请届时与上表逐格核对）')

# ---------------- 五、两池嵌套 ----------------
say('\n--- 五、两池嵌套（611 天）---')
Z3, Z8 = DATA['csi300']['z0'], DATA['csi800']['z0']
assert np.array_equal(Z3['dates'], Z8['dates'])
share, notin = [], []
for i in np.flatnonzero(DATA['csi300']['keep']):
    s3 = set(Z3['inst'][Z3['cut'][i]:Z3['cut'][i + 1]]); s8 = set(Z8['inst'][Z8['cut'][i]:Z8['cut'][i + 1]])
    notin.append(len(s3 - s8)); share.append(len(s3 & s8) / len(s8))
share = np.array(share); assert len(share) == N611
say('  CSI300 不在 CSI800 中的股票：最多 %d 只/天，有此情况的天数 %d' % (max(notin), sum(x > 0 for x in notin)))
say('  CSI300 占 CSI800 截面比例：均值 %.4f，最小 %.4f，最大 %.4f' % (share.mean(), share.min(), share.max()))
rec('611', 'both', '', 'nesting', 'share_mean', float(share.mean())); rec('611', 'both', '', 'nesting', 'share_min', float(share.min()))
rec('611', 'both', '', 'nesting', 'share_max', float(share.max())); rec('611', 'both', '', 'nesting', 'max_300_not_in_800', int(max(notin)))
for c in CON:
    a, b = D611['csi300', c], D611['csi800', c]
    assert a.index.equals(b.index)
    rd = float(np.corrcoef(a, b)[0, 1])
    qa = a.groupby(a.index.to_period('Q')).mean(); qb = b.groupby(b.index.to_period('Q')).mean()
    rq = float(np.corrcoef(qa, qb)[0, 1])
    say('  %s：两池种子平均逐日差值的相关系数 %.2f（%.4f）；10 个季度均值的相关系数 %.2f' % (CON_NAME[c], rd, rd, rq))
    rec('611', 'both', c, 'nesting', 'corr_daily', rd); rec('611', 'both', c, 'nesting', 'corr_quarter', rq)

# ---------------- 六、台账 #21 旁注：同配置种子对逐日差值的一阶自相关 ----------------
def ar1_block(root, window, ndays, first, met, detail):
    """同一配置两两种子（120 对）逐日差值的一阶自相关；met = RIC（主）或 IC（补充，论文表 daily 也含 IC）。"""
    for U in UNIS:
        allv, cm, allo = [], [], []
        for cfg in DAILY_CFGS:
            x = pd.read_csv('%s/%s_%s.csv' % (root, U, cfg))
            m = x.pivot(index='seed', columns='date', values=met)
            assert m.shape == (16, ndays) and m.columns[0] == first and m.columns[-1] == END and not m.isna().any().any(), (U, cfg)
            v = m.values
            # 2026-10-10：主口径改为标准样本 ACF（acf）；旧口径滞后段 Pearson 相关（acf_lagcorr）并列作参照
            pairs = list(itertools.combinations(range(16), 2))
            a1 = np.array([acf(v[i] - v[j], 1) for i, j in pairs])
            a1o = np.array([acf_lagcorr(v[i] - v[j], 1) for i, j in pairs])
            assert len(a1) == 120
            allv.append(a1); cm.append(a1.mean()); allo.append(a1o)
            if detail:
                say('  %s %-15s 120 对：一阶自相关均值 %.3f（最小 %.3f，最大 %.3f）［旧口径均值 %.3f］' % (
                    U, cfg, a1.mean(), a1.min(), a1.max(), a1o.mean()))
            rec(window, U, cfg, 'ar1_pairs_' + met, 'mean', float(a1.mean()))
            rec(window, U, cfg, 'ar1_pairs_' + met, 'mean_lagcorr', float(a1o.mean()))
        allv = np.concatenate(allv); allo = np.concatenate(allo)
        say('  %s %-3s 7 个配置合计 %d 对：均值 %.3f；配置均值范围 %.3f–%.3f［旧口径均值 %.3f］' % (
            U, met, len(allv), allv.mean(), min(cm), max(cm), allo.mean()))
        rec(window, U, 'all7', 'ar1_pairs_' + met, 'mean', float(allv.mean()))
        rec(window, U, 'all7', 'ar1_pairs_' + met, 'mean_lagcorr', float(allo.mean()))
        rec(window, U, 'all7', 'ar1_pairs_' + met, 'cfg_mean_min', float(min(cm)))
        rec(window, U, 'all7', 'ar1_pairs_' + met, 'cfg_mean_max', float(max(cm)))


say('\n--- 六、台账 #21「逐日差值一阶自相关约 0.6」：同一配置两两种子逐日差值（w611/backup_server/daily_ic）；'
    '标准样本 ACF，［］内为旧口径滞后段 Pearson 相关 ---')
say('  RankIC（主）：')
ar1_block('w611/backup_server/daily_ic', '611', N611, START, 'RIC', True)
say('  IC（补充，只给合计）：')
ar1_block('w611/backup_server/daily_ic', '611', N611, START, 'IC', False)

# =====================================================================
say('\n' + '=' * 20 + ' 619 天（2020-06-17..2022-12-30，仅供脚注；11 个季度，2020Q2 只有 8 天）' + '=' * 20)
LEDGER = {('csi300', 'aligned'): dict(mean=0.00010, sd=0.01157, pos=6, p=0.979, sd_r=0.0116, pw=0.099, dmul=4.4, n=171),
          ('csi800', 'aligned'): dict(mean=-0.00067, sd=0.01418, pos=8, p=0.879, sd_r=0.0142, pw=0.083, dmul=5.3, n=256)}
# 2026-10-10：619 天 k=16 集成 real_si−base 逐日 DM-HAC（lag 5）p，从 ens_si.py 的 619 天输出 ens_si_output.txt 读取（只作复现核对）
import re
with open('ens_si_output.txt', encoding='utf-8') as fh:
    _m = re.findall(r'real_si−base：逐日均值 [-+]?[\d.]+，更优 \d+/619 天，DM-HAC p=([\d.e-]+)', fh.read())
assert len(_m) == 2, ('ens_si_output.txt 中 619 天 real_si−base DM-HAC 行应有 2 行（CSI300、CSI800）', _m)
ENS_SI_619 = {'csi300': float(_m[0]), 'csi800': float(_m[1])}
for U in UNIS:
    G = DATA[U]; dts = pd.DatetimeIndex(pd.to_datetime(G['z0']['dates']))
    for c, (ga, gb) in CON.items():
        Dm = G['ric'][ga] - G['ric'][gb]
        assert Dm.shape == (16, N619)
        say('\n---- %s ｜ %s ｜ 619 天 ----' % (U, CON_NAME[c]))
        r = quarter_test(Dm, dts)
        assert r['Q'] == 11 and r['qs'][0] == '2020Q2' and r['nq'][0] == 8, (r['qs'], r['nq'])
        print_quarters(r, '619', U, c, 16)
        pw, dd, nn = print_power(r['sd'], r['Q'], '619', U, c)
        if (U, c) in LEDGER:
            L0 = LEDGER[U, c]
            pw_r, dd_r, nn_r = print_power(L0['sd_r'], 11, '619', U, c, tag='（按台账 #47(b) 取整 SD %.4f 复算）' % L0['sd_r'])
            ok = (abs(r['mean'] - L0['mean']) < 6e-6 and abs(r['sd'] - L0['sd']) < 6e-6 and r['pos'] == L0['pos']
                  and abs(r['p'] - L0['p']) < 1.5e-3 and abs(pw_r - L0['pw']) < 1e-3 and nn_r == L0['n']
                  and abs(dd_r / DELTA - L0['dmul']) < 0.05)
            assert ok, ('619 天季度检验未复现台账 #42/#47(b)', U, c, r['mean'], r['sd'], r['pos'], r['p'], pw_r, dd_r, nn_r)
            say('  已复现台账 #42（季度均值/SD/为正数/p）与 #47(b)（功效、效应倍数、季度数）')
        # 2026-10-10：619 天的种子平均逐日差值 HAC p 与 16 模型集成 DM-HAC p 由本脚本重算（此前报告中为引用值）；
        # 只给正态参照与 KV 临界值（T=611 的模拟分布不适用于 T=619）
        hac_rows(Dm.mean(0), '种子平均逐日差值 HAC（619 天）', '619', U, c, 'seedavg', sim=False)
        E619 = G['ensr'][ga] - G['ensr'][gb]
        assert len(E619) == N619
        hac_rows(E619, '16 模型集成逐日差值 DM-HAC（619 天）', '619', U, c, 'ens16', sim=False)
        if c == 'aligned':
            p5 = 2 * stats.norm.sf(abs(nw_t(E619, 5)[0]))
            assert abs(p5 - ENS_SI_619[U]) <= 5.01e-5, ('619 天集成 DM-HAC 未复现 ens_si_output.txt', U, p5, ENS_SI_619[U])
            say('  已复现 ens_si_output.txt（ens_si.py 在 MASTER/ 的 619 天输出）real_si−base lag 5 DM-HAC p=%.3g：本脚本 %.5f' % (
                ENS_SI_619[U], p5))
say('\n---- 619 天：台账 #21 旁注（同配置种子对逐日差值一阶自相关，原 backup_server/daily_ic）----')
ar1_block('backup_server/daily_ic', '619', N619, '2020-06-17', 'RIC', False)
ar1_block('backup_server/daily_ic', '619', N619, '2020-06-17', 'IC', False)

pd.DataFrame(qrows).to_csv('r3_out/time_quarters.csv', index=False)
pd.DataFrame(summ).to_csv('r3_out/time_summary.csv', index=False)
say('\n逐季明细写入 r3_out/time_quarters.csv，汇总数字写入 r3_out/time_summary.csv')
out.close()
