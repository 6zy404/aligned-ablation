"""r3_table7：表 7（逐日检验把"同方法不同种子"判为不同的比例）每格的种子层面 95% 区间（第三份审阅意见 02；2026-10-10）。
问题：原表 7 用 Wilson 区间（n=840），把 840 对当成独立伯努利试验；实际每个种子进入 15 对，这个比例是 16 个种子上的二阶 U 统计量。
目标量：固定这 7 个配置与这一测试窗口，对训练随机性（种子）取平均的拒绝概率。区间以 611 天测试窗口为条件，不推广到其他时期。
做法：
  1) 逐对检验：读 w611/D_pairs.csv（analyze_D.py 在 w611 中的输出）的 p_t、p_w、p_dm，并由 w611/backup_server/daily_ic 逐对重算核对；
  2) 分块自助（DM 在零假设下的真实水平、自助校准后的拒绝）：按修正后的 analyze_bootstrap.py（每对独立块下标、随机种子 20260929、
     相同抽取顺序）逐对重算 L=10 与 L=20，汇总后须与 w611/analyze_bootstrap_rates.csv 逐位一致（不一致即停止）；
  3) 种子同步自助：16 个种子编号有放回抽样，7 个配置用同一组抽样，重采样后两个位置是同一原始种子的配对剔除，B=10000，
     取 2.5% / 97.5% 百分位；所有格共用同一组抽样（共同随机数，便于格间作差）；
  4) 交叉核对：Hoeffding 二阶 U 统计量（核取 7 个配置的平均）的无偏方差，θ ± 1.96·SE 的正态区间；
  5) 等效独立配对数 n_eff = s² / SE²：s² 是 840 个逐对值的总体方差（0/1 格即 θ(1−θ)），SE 由区间宽度 /(2×1.96) 反推
     （自助用百分位区间；U 统计量直接用其 SE）。另列 Wilson（n=840，原表做法）供对照。
  补充：校准格 RankIC − IC 之差（同一批模型）与 P(比例 ≤ 5%)；配置加种子两层自助（推广到"新方法"的敏感性）；
        拒绝集中的种子；互不重叠 56 对的设计；蒙特卡洛稳定性（每对独立下标，另换 4 个随机种子重跑校准拒绝率与真实水平）。
输入：w611/D_pairs.csv、preds/{csi300,csi800}_{7 配置}_daily.csv、w611/analyze_bootstrap_rates.csv。
窗口：611 天（2020-07-01..2022-12-30）。
输出：r3_out/table7_output.txt、r3_out/table7_intervals.csv、r3_out/table7_pairs.csv（逐对 p 值与自助结果）。
用法：在 MASTER/ 下 python r3_table7.py（仅 CPU；分块自助 5 组随机种子并行，约 5 分钟）。"""
import itertools, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats

T = ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']
UNIS, METS, LS = ('csi300', 'csi800'), ('IC', 'RIC'), (10, 20)
LAG, ALPHA, BB = 5, 0.05, 999                 # 与 analyze_bootstrap.py 相同
BOOT_SEED, MC_SEEDS = 20260929, (11, 12, 13, 14)
START, NDAY, NS, NB = '2020-07-01', 611, 16, 10000
W = 'w611'


# ---------------- 与 analyze_D.py / analyze_bootstrap.py 逐字相同的检验 ----------------
def dm_hac(d, lag=LAG):
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    v = e @ e / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n
    z = d.mean() / np.sqrt(v / n)
    return 2 * stats.norm.sf(abs(z))


def hac_z(D, lag=LAG):
    D = np.atleast_2d(np.asarray(D, float)); n = D.shape[1]
    E = D - D.mean(1, keepdims=True)
    v = (E * E).sum(1) / n
    for l in range(1, lag + 1):
        v = v + 2 * (1 - l / (lag + 1)) * (E[:, l:] * E[:, :-l]).sum(1) / n
    return D.mean(1) / np.sqrt(v / n)


def cbb_indices(n, L, B, rng):
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % n
    return idx.reshape(B, nb * L)[:, :n]


def load(U):
    D = {t: pd.read_csv(f"preds/{U}_{t}_daily.csv") for t in T}
    D = {t: d.loc[d.date.between(START, "2022-12-30")] for t,d in D.items()}
    ref = D[T[0]][D[T[0]].seed == 0].date.values
    assert len(ref) == NDAY and ref[0] == START, (U, len(ref), ref[0])
    for t, df in D.items():
        assert sorted(df.seed.unique()) == list(range(NS)), (U, t)
        for s in range(NS):
            assert (df[df.seed == s].date.values == ref).all(), (U, t, s)
    return D, len(ref)


def boot_run(seed):
    """按修正后的 analyze_bootstrap.py 的循环与抽取顺序（每对独立下标）逐对返回 p_boot 与零假设下的拒绝率。"""
    rng = np.random.default_rng(seed); res = {}
    crit = stats.norm.ppf(1 - ALPHA / 2)
    for U in UNIS:
        D, n = load(U)
        for metric in METS:
            for L in LS:
                pb, sz = [], []
                for t in T:
                    S = {s: D[t][D[t].seed == s][metric].values for s in range(NS)}
                    for a, b in itertools.combinations(range(NS), 2):
                        d = S[a] - S[b]
                        z = float(hac_z(d)[0]); e = d - d.mean()
                        IDX = cbb_indices(n, L, BB, rng)
                        zb = hac_z(e[IDX])
                        pb.append((np.sum(np.abs(zb) >= abs(z)) + 1) / (BB + 1))
                        sz.append(np.mean(np.abs(zb) > crit))
                res[(U, metric, L)] = (np.array(pb), np.array(sz))
    return seed, res


# ---------------- 区间 ----------------
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def unbiased_var(K):
    """K：对称 NS×NS 核（对角 nan）。二阶 U 统计量的无偏方差（Hoeffding），θ² 用互不相交配对乘积的均值估计。"""
    n = K.shape[0]; Kz = np.nan_to_num(K)
    iu = np.triu_indices(n, 1); h = Kz[iu]; N = len(h); U = h.mean()
    S = Kz.sum(1)
    tot_sq = h.sum() ** 2; same = (h ** 2).sum()
    share1 = (S ** 2).sum() - (Kz ** 2).sum()        # 恰好共享一个种子的有序配对对之和
    disj = tot_sq - same - share1
    n_disj = N * N - N - N * 2 * (n - 2)
    Q0 = disj / n_disj; Q1 = share1 / (N * 2 * (n - 2)); Q2 = same / N
    z1, z2 = Q1 - Q0, Q2 - Q0
    return U, (2 * (n - 2) * z1 + z2) / N, z1, z2


def main():
    os.makedirs('r3_out', exist_ok=True)
    sys.stdout.reconfigure(encoding='utf-8')
    out = open('r3_out/table7_output.txt', 'w', encoding='utf-8')

    def say(*a):
        s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

    t0 = time.time()
    say('r3_table7（2026-10-10）：表 7 每格的种子层面 95%% 区间。窗口 %d 天（%s 起）；7 配置 × 120 对 = 840 对 / 格。' % (NDAY, START))
    with Pool(1 + len(MC_SEEDS)) as pool:
        boot_async = pool.map_async(boot_run, (BOOT_SEED,) + MC_SEEDS)

        # 1) 逐对检验，与 w611/D_pairs.csv 核对
        rows = []
        for U in UNIS:
            D, n = load(U)
            for metric in METS:
                for t in T:
                    S = {s: D[t][D[t].seed == s][metric].values for s in range(NS)}
                    for a, b in itertools.combinations(range(NS), 2):
                        x, y = S[a], S[b]; d = x - y
                        rows.append(dict(universe=U, metric=metric, tag=t, a=a, b=b, diff=d.mean(),
                                         p_t=stats.ttest_rel(x, y).pvalue, p_w=stats.wilcoxon(d).pvalue, p_dm=dm_hac(d)))
        P = pd.DataFrame(rows)
        ref = pd.read_csv('%s/D_pairs.csv' % W)
        m = P.merge(ref, on=['universe', 'metric', 'tag', 'a', 'b'], suffixes=('', '_ref'))
        assert len(m) == len(P) == len(ref) == 3360, (len(m), len(P), len(ref))
        for c in ('diff', 'p_t', 'p_w', 'p_dm'):
            mx = float(np.abs(m[c] - m[c + '_ref']).max())
            say('核对 %-4s 逐对重算 vs w611/D_pairs.csv 最大差 %.1e' % (c, mx)); assert mx < 1e-12, (c, mx)
        P = m[['universe', 'metric', 'tag', 'a', 'b', 'diff', 'p_t', 'p_w', 'p_dm']].copy()
        say('逐对检验完成（%.0f 秒），等待分块自助（%d 组随机种子并行）……' % (time.time() - t0, 1 + len(MC_SEEDS)))
        boots = dict(boot_async.get())
    say('分块自助完成（%.0f 秒）' % (time.time() - t0))

    # 2) 主随机种子的逐对自助结果并入，汇总须与 w611/analyze_bootstrap_rates.csv 逐位一致
    main_res = boots[BOOT_SEED]
    P = P.set_index(['universe', 'metric']).sort_index()
    parts = []
    for U in UNIS:
        for met in METS:
            g = P.loc[(U, met)].reset_index()
            # 自助的循环顺序与 analyze_D 相同：配置 T 的顺序 × combinations(16, 2)
            order = pd.DataFrame([(t, a, b) for t in T for a, b in itertools.combinations(range(NS), 2)], columns=['tag', 'a', 'b'])
            g = order.merge(g, on=['tag', 'a', 'b'], how='left'); assert len(g) == 840 and g.p_t.notna().all()
            g['universe'], g['metric'] = U, met
            for L in LS:
                pb, sz = main_res[(U, met, L)]
                g['p_boot%d' % L] = pb; g['size%d' % L] = sz
            parts.append(g)
    P = pd.concat(parts, ignore_index=True)
    P.to_csv('r3_out/table7_pairs.csv', index=False)
    br = pd.read_csv('%s/analyze_bootstrap_rates.csv' % W, float_precision='round_trip').set_index(['universe', 'metric', 'L'])
    for (U, met), g in P.groupby(['universe', 'metric']):
        for L in LS:
            r = br.loc[(U, met, L)]
            kb, kd = int((g['p_boot%d' % L] < ALPHA).sum()), int((g.p_dm < ALPHA).sum()); got_s = g['size%d' % L].mean()
            say('核对 %s %-3s L=%d：校准拒绝 %d/840（csv %.6f×840）  真实水平 %.9f（csv %.9f）  DM 原始 %d/840（csv %.6f×840）' % (
                U, met, L, kb, r.boot_reject * 840, got_s, r.dm_true_size, kd, r.dm_reject * 840))
            # 拒绝数按整数逐个比较（比例是 k/840）；真实水平是 840 个比例的均值，只差求和顺序
            assert kb == round(r.boot_reject * 840) and kd == round(r.dm_reject * 840) and abs(got_s - r.dm_true_size) < 1e-12, (U, met, L)

    # 3) 核矩阵与种子同步自助
    ROWS = [('v_t', 'Daily t'), ('v_w', 'Wilcoxon'), ('v_dm', 'DM-HAC(5) raw'),
            ('size10', 'DM size under null, L=10'), ('size20', 'DM size under null, L=20'),
            ('v_b10', 'DM bootstrap-calibrated, L=10'), ('v_b20', 'DM bootstrap-calibrated, L=20')]
    P['v_t'] = (P.p_t < ALPHA).astype(float); P['v_w'] = (P.p_w < ALPHA).astype(float); P['v_dm'] = (P.p_dm < ALPHA).astype(float)
    P['v_b10'] = (P.p_boot10 < ALPHA).astype(float); P['v_b20'] = (P.p_boot20 < ALPHA).astype(float)
    rng = np.random.default_rng(20261010)
    IDXS = rng.integers(0, NS, size=(NB, NS))
    CL = rng.integers(0, len(T), size=(NB, len(T)))              # 两层自助用的配置抽样
    iu0, iu1 = np.triu_indices(NS, 1)
    A, Bq = IDXS[:, iu0], IDXS[:, iu1]; OK = A != Bq; NOK = OK.sum(1)
    assert NOK.min() > 0

    def kernel(g, col):
        H = np.full((len(T), NS, NS), np.nan)
        for ci, t in enumerate(T):
            gg = g[g.tag == t]
            H[ci, gg.a.values, gg.b.values] = gg[col].values; H[ci, gg.b.values, gg.a.values] = gg[col].values
        return H

    res, DRAWS = [], {}
    for (U, met), g in P.groupby(['universe', 'metric'], sort=False):
        for col, nm in ROWS:
            H = kernel(g, col); Hz = np.nan_to_num(H)
            Kbar = H.mean(0)                                          # 7 个配置的平均核（对角 nan）
            theta = g[col].mean(); s2 = float(((g[col] - theta) ** 2).mean())
            Vc = Hz[:, A, Bq]                                         # (7, NB, 120)
            share_c = (Vc * OK).sum(2) / NOK                          # 每个配置在重采样下的比例
            bs = share_c.mean(0)                                      # 种子同步：7 个配置共用同一组种子
            bh = np.take_along_axis(share_c.T, CL, 1).mean(1)         # 两层：配置有放回 + 种子同步
            DRAWS[(U, met, col)] = bs
            lo, hi = np.quantile(bs, [.025, .975]); se_w = (hi - lo) / (2 * 1.96)
            Uh, vU, z1, z2 = unbiased_var(Kbar); seU = np.sqrt(max(vU, 0))
            assert abs(Uh - theta) < 1e-12
            binary = col.startswith('v_')
            wl, wh = wilson(round(theta * 840), 840) if binary else (np.nan, np.nan)
            res.append(dict(universe=U, metric=met, row=nm, col=col, rate=theta, k=int(round(theta * 840)) if binary else np.nan,
                            boot_lo=lo, boot_hi=hi, boot_sd=bs.std(ddof=1), u_se=seU, u_lo=theta - 1.96 * seU, u_hi=theta + 1.96 * seU,
                            zeta1=z1, zeta2=z2, wil_lo=wl, wil_hi=wh, s2=s2,
                            neff_boot=s2 / se_w ** 2, neff_boot_sd=s2 / bs.var(ddof=1), neff_u=s2 / vU if vU > 0 else np.nan,
                            width_ratio_vs_wilson=(hi - lo) / (wh - wl) if binary else np.nan,
                            hier_lo=np.quantile(bh, .025), hier_hi=np.quantile(bh, .975),
                            p_le5=float(np.mean(bs <= 0.05)), lo1s=float(np.quantile(bs, .05))))
    R = pd.DataFrame(res); R.to_csv('r3_out/table7_intervals.csv', index=False)

    say('\n=== 表 7（611 天）：点估计 [种子同步自助 95%% 百分位区间]（B=%d，7 个配置共用同一组种子抽样，剔除同一原始种子构成的配对）===' % NB)
    say('%-32s %-24s %-24s %-24s %-24s' % ('行', 'CSI300 IC', 'CSI300 RankIC', 'CSI800 IC', 'CSI800 RankIC'))
    for col, nm in ROWS:
        cells = []
        for U in UNIS:
            for met in METS:
                x = R[(R.universe == U) & (R.metric == met) & (R.col == col)].iloc[0]
                cells.append('%.1f [%.1f, %.1f]' % (100 * x.rate, 100 * x.boot_lo, 100 * x.boot_hi))
        say('%-32s %-24s %-24s %-24s %-24s' % (nm, *cells))

    say('\n=== 交叉核对：Hoeffding U 统计量（无偏方差）正态 95% 区间；Wilson（n=840，原表做法）；等效独立配对数 ===')
    say('n_eff = s²/SE²，SE 由区间宽度/(2×1.96) 反推；s² 为 840 个逐对值的总体方差（0/1 格即 θ(1−θ)）')
    say('%-7s %-4s %-31s %6s | %-15s %6s | %-15s %6s | %-15s %5s | %-15s' % (
        '池', '指标', '行', '点估计', '同步自助', 'n_eff', 'U 统计量', 'n_eff', 'Wilson(840)', '宽度比', '两层(配置+种子)'))
    for _, x in R.iterrows():
        say('%-7s %-4s %-31s %5.1f%% | [%4.1f, %4.1f]%s %6.0f | [%4.1f, %4.1f]%s %6.0f | %-15s %5s | [%4.1f, %4.1f]' % (
            x.universe, x.metric, x.row, 100 * x.rate, 100 * x.boot_lo, 100 * x.boot_hi, '  ', x.neff_boot,
            100 * x.u_lo, 100 * x.u_hi, '  ', x.neff_u,
            '[%4.1f, %4.1f]' % (100 * x.wil_lo, 100 * x.wil_hi) if not np.isnan(x.wil_lo) else '-',
            '%.2f' % x.width_ratio_vs_wilson if not np.isnan(x.width_ratio_vs_wilson) else '-',
            100 * x.hier_lo, 100 * x.hier_hi))
    b = R[R.col.str.startswith('v_')]
    say('0/1 各格：同步自助区间宽度 / Wilson 宽度 = %.2f–%.2f；n_eff（自助）%.0f–%.0f，（U 统计量）%.0f–%.0f（原表按 840 计）' % (
        b.width_ratio_vs_wilson.min(), b.width_ratio_vs_wilson.max(), b.neff_boot.min(), b.neff_boot.max(),
        b.neff_u.min(), b.neff_u.max()))
    say('注：复核者建议"DM size under null"行不加种子区间——该行的主要不确定性来自块长（L=10 与 L=20 之差），种子区间窄只说明 840 对平均掉了种子差异。')

    say('\n=== 补充 1：DM 原始与校准格相对 5% 的位置（种子同步自助）===')
    for col, nm in (('v_dm', 'DM 原始'), ('v_b10', '校准 L=10'), ('v_b20', '校准 L=20')):
        for U in UNIS:
            for met in METS:
                x = R[(R.universe == U) & (R.metric == met) & (R.col == col)].iloc[0]
                say('  %-9s %s %-3s %5.1f%%  P(比例 ≤ 5%%) = %.4f  单侧 95%% 下界 %.1f%%  U 统计量下界 %.1f%%' % (
                    nm, U, met, 100 * x.rate, x.p_le5, 100 * x.lo1s, 100 * x.u_lo))
    say('=== 补充 2：同一批模型 RankIC 与 IC 校准拒绝率之差（同一组种子抽样）===')
    for U in UNIS:
        for col in ('v_dm', 'v_b10', 'v_b20'):
            d = DRAWS[(U, 'RIC', col)] - DRAWS[(U, 'IC', col)]
            pt = R[(R.universe == U) & (R.metric == 'RIC') & (R.col == col)].rate.iloc[0] - \
                R[(R.universe == U) & (R.metric == 'IC') & (R.col == col)].rate.iloc[0]
            say('  %s %-6s RankIC − IC = %+.1f pp  95%% [%+.1f, %+.1f]  P(差 ≤ 0) = %.4f' % (
                U, col, 100 * pt, 100 * np.quantile(d, .025), 100 * np.quantile(d, .975), np.mean(d <= 0)))

    say('=== 补充 3：拒绝集中在哪些种子（7 个配置合计；一个配对同时计入两个种子）===')
    for col, nm in (('v_dm', 'DM 原始'), ('v_b10', '校准 L=10')):
        for (U, met), g in P.groupby(['universe', 'metric'], sort=False):
            rj = g[g[col] > 0]; cnt = pd.concat([rj.a, rj.b]).value_counts()
            top = ', '.join('种子 %d：%d' % (s, c) for s, c in cnt.head(3).items())
            say('  %-9s %s %-3s 拒绝 %3d 对；涉及最多的种子 %s' % (nm, U, met, len(rj), top))

    say('=== 补充 4：互不重叠的 8 对 / 配置（(0,1),(2,3),…,(14,15)，共 56 对 / 格，配置内不共享种子），Wilson 区间 ===')
    for (U, met), g in P.groupby(['universe', 'metric'], sort=False):
        gd = g[(g.b == g.a + 1) & (g.a % 2 == 0)]; assert len(gd) == 56
        s = []
        for col, nm in (('v_t', 't'), ('v_w', 'W'), ('v_dm', 'DM'), ('v_b10', '校准10'), ('v_b20', '校准20')):
            k = int(gd[col].sum()); lo, hi = wilson(k, 56)
            s.append('%s %d/56=%.1f%% [%.1f, %.1f]' % (nm, k, 100 * k / 56, 100 * lo, 100 * hi))
        say('  %s %-3s %s' % (U, met, ' | '.join(s)))

    say('=== 补充 5：蒙特卡洛稳定性（每对独立块下标；主随机种子 %d 与另外 %d 个随机种子）===' % (BOOT_SEED, len(MC_SEEDS)))
    for U in UNIS:
        for met in METS:
            for L in LS:
                rb = [float(np.mean(boots[s][(U, met, L)][0] < ALPHA)) for s in (BOOT_SEED,) + MC_SEEDS]
                rs = [float(np.mean(boots[s][(U, met, L)][1])) for s in (BOOT_SEED,) + MC_SEEDS]
                say('  %s %-3s L=%d  校准拒绝率 %s（范围 %.1f–%.1f，SD %.2f pp）  真实水平 %s' % (
                    U, met, L, ' '.join('%.1f' % (100 * r) for r in rb), 100 * min(rb), 100 * max(rb),
                    100 * np.std(rb, ddof=1), ' '.join('%.2f' % (100 * r) for r in rs)))
    say('\n输出：r3_out/table7_output.txt、r3_out/table7_intervals.csv、r3_out/table7_pairs.csv（%.0f 秒）' % (time.time() - t0))
    out.close()


if __name__ == '__main__':
    main()
