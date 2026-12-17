"""台账 #18「种子 0–15 无系统偏差」按 611 天重算，并补审阅意见 08 复核者遗漏的低功效问题（2026-10-10）。
sec_setup 原写 'Seeds 0--15 show no unusual spread ... (Brown--Forsythe p=0.86)'：8 对 16 个种子，检验功效很低，
「不显著」不能读成「相同」，所以除 Brown–Forsythe p 外补 SD 比及其 F 分布 95% 区间，均值差的 Welch 95% 区间与
80% 功效下的最小可检出差。
对象：gru158、CSI300、统一协议（lr 1e-5、25 轮、不早停）。8 个随机大数种子（seedchk_seeds.txt，rng 20260910 生成，
本机 5060 Ti 训练）对 gru158 seed 0–15（服务器训练）。
输入：preds/csi300_gru158_seedchk_daily.csv（seed 0 + 8 个随机种子）、preds/csi300_gru158_daily.csv（0–15），均为本机推理；
      seedchk_seeds.txt。611 天另与 w611/results_seedchk、w611/backup_server/results_csi300/gru158_*.csv 核对；
      619 天另用原始记录（results_seedchk/*.csv、backup_server/results_csi300/gru158_*.csv）复现台账 #18 原值。
统计口径与 verify_all.py #18 相同：SD ddof=1；Brown–Forsythe = levene(center='median')；Welch t 及 Welch–Satterthwaite 95% CI；
最小可检出差 = 合并 SD × 使双侧 α=0.05、df=22 的非中心 t 功效达 0.8 的标准化差（n=16 对 8）；
（2026-10-10 起取功效 = 0.8 的连续根（brentq），不再取 0.001 网格点，故与 verify_all.py #18 的网格值差约 2e-6）。
SD 比 = 随机种子 SD / 0–15 SD；方差比 F = s_y²/s_x² ~ F(7, 15)，95% CI 为 [F/F₀.₉₇₅(7,15), F/F₀.₀₂₅(7,15)] 再开方。
窗口：主口径 611 天；619 天单独成块。
输出：r3_out/seedchk_output.txt
用法：在 MASTER/ 下 python r3_seedchk.py"""
import math, os
import numpy as np, pandas as pd
from scipy import stats, optimize

START = '2020-07-01'
OUT = 'r3_out'
os.makedirs(OUT, exist_ok=True)
LOG = []
SEEDS = [int(s) for s in open('seedchk_seeds.txt').read().split()]
assert len(SEEDS) == 8 and 0 not in SEEDS


def say(s=''):
    print(s, flush=True)
    LOG.append(s)


def per_seed(path, window):
    d = pd.read_csv(path)
    if window == '611':
        d = d[d.date >= START]
    g = d.groupby('seed')
    assert g.size().eq(611 if window == '611' else 619).all(), (path, window)
    if window == '611':
        assert (g.date.min() == START).all()
    return g.RIC.mean(), d


def _pow2(tc, df, nc):
    """双侧功效 P(T>tc)+P(T<−tc)，T ~ 非中心 t(df, nc)。与 paper_tables.py 相同（2026-10-10）：
    scipy 1.17.1 的 nct.cdf(−tc, df, nc) 在 nc 较大时返回 nan；nan 时左尾改用等价式 nct.sf(tc, df, −nc)，
    并核对 nc>3、取值在 [0, Φ(−nc)] 内；非 nan 时与原写法逐位相同。"""
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)
    assert not np.isnan(up), ('nct 右尾 nan', tc, df, nc)
    if np.isnan(lo):
        lo = stats.nct.sf(tc, df, -nc)
        assert nc > 3 and 0 <= lo <= stats.norm.cdf(-nc) * (1 + 1e-9), ('nct 左尾 nan 且替代值不可信', tc, df, nc, lo)
    return up + lo


def stats_block(y, x):
    """y：8 个随机种子；x：seed 0–15。"""
    ny, nx = len(y), len(x)
    assert (ny, nx) == (8, 16)
    sy, sx = y.std(ddof=1), x.std(ddof=1)
    F = sy ** 2 / sx ** 2
    lo = math.sqrt(F / stats.f.ppf(.975, ny - 1, nx - 1)); hi = math.sqrt(F / stats.f.ppf(.025, ny - 1, nx - 1))
    pF = 2 * min(stats.f.cdf(F, ny - 1, nx - 1), stats.f.sf(F, ny - 1, nx - 1))
    bf = stats.levene(y, x, center='median').pvalue
    wp = stats.ttest_ind(y, x, equal_var=False).pvalue
    v1, v2 = x.var(ddof=1) / nx, y.var(ddof=1) / ny
    dfw = (v1 + v2) ** 2 / (v1 ** 2 / (nx - 1) + v2 ** 2 / (ny - 1))
    h = stats.t.ppf(.975, dfw) * math.sqrt(v1 + v2)
    md = y.mean() - x.mean()
    sp = math.sqrt(((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2))
    df2 = nx + ny - 2; tc = stats.t.ppf(.975, df2); se1 = math.sqrt(1 / nx + 1 / ny)
    # 2026-10-10：原为 0.001 步长网格上第一个功效 ≥0.8 的点（611 天取到 1.270，偏高约 6e-4，最小可检出差偏大约 2e-6）；
    # 改为功效 = 0.8 的连续根（brentq），功效用 nan 安全的 _pow2。
    f = lambda d: _pow2(tc, df2, d / se1) - .8
    assert f(0.01) < 0 < f(5)
    dmin = optimize.brentq(f, 0.01, 5, xtol=1e-12, rtol=1e-12)
    say('  随机种子（n=8）均值 %.5f  SD %.5f ；seed 0–15（n=16）均值 %.5f  SD %.5f' % (y.mean(), sy, x.mean(), sx))
    say('  SD 比（随机 / 0–15）%.3f，95%% CI [%.3f, %.3f]（F(7,15)）；方差比 F 检验 p=%.2g ；Brown–Forsythe p=%.2g（%.3f）' % (sy / sx, lo, hi, pF, bf, bf))
    say('  均值差（随机 − 0–15）%+.5f，Welch p=%.2g，95%% CI [%+.5f, %+.5f]（Welch df %.1f）' % (md, wp, md - h, md + h, dfw))
    say('  80%% 功效最小可检出差 %.5f（合并 SD %.5f × 标准化 %.6f，连续根）' % (dmin * sp, sp, dmin))
    return dict(my=y.mean(), sy=sy, mx=x.mean(), sx=sx, ratio=sy / sx, lo=lo, hi=hi, pF=pF, bf=bf, md=md, wp=wp,
                cl=md - h, ch=md + h, mdd=dmin * sp)


R = {}
for w in ('611', '619'):
    sc, dsc = per_seed('preds/csi300_gru158_seedchk_daily.csv', w)
    gr, dgr = per_seed('preds/csi300_gru158_daily.csv', w)
    assert sorted(sc.index) == sorted([0] + SEEDS) and list(gr.index) == list(range(16))
    y = sc.loc[SEEDS].values; x = gr.values
    say('=' * 100)
    say('%s 天%s：预测库（本机推理）' % (w, '（主口径，2020-07-01..2022-12-30）' if w == '611' else '（旧口径，仅脚注）'))
    say('=' * 100)
    R[w] = stats_block(y, x)
    a = dsc[dsc.seed == 0].sort_values('day'); b = dgr[dgr.seed == 0].sort_values('day')
    assert (a.date.values == b.date.values).all()
    say('  seed 0：seedchk（本机 5060 Ti 训练）%.8f vs gru158（服务器训练）%.8f，差 %+.1e；逐日 RankIC 最大差 %.1e'
        % (sc[0], gr[0], sc[0] - gr[0], np.abs(a.RIC.values - b.RIC.values).max()))
    R[w]['d0'] = sc[0] - gr[0]
    if w == '611':
        for s in [0] + SEEDS:
            v = pd.read_csv('w611/results_seedchk/gru158_seedchk_%d.csv' % s).RankIC.iloc[0]
            assert abs(v - sc[s]) < 1e-12, (s, v, sc[s])
        for s in range(16):
            v = pd.read_csv('w611/backup_server/results_csi300/gru158_%d.csv' % s).RankIC.iloc[0]
            assert abs(v - gr[s]) < 1e-12, (s, v, gr[s])
        say('  核对：与 w611/results_seedchk、w611/backup_server/results_csi300/gru158_*.csv 的 RankIC 一致')
    say()

say('=' * 100)
say('619 天，原始记录（台账 #18 原口径：随机种子 = results_seedchk/*.csv，0–15 = backup_server/results_csi300/gru158_*.csv 服务器记录）')
say('=' * 100)
y = np.array([pd.read_csv('results_seedchk/gru158_seedchk_%d.csv' % s).RankIC.iloc[0] for s in SEEDS])
x = np.array([pd.read_csv('backup_server/results_csi300/gru158_%d.csv' % s).RankIC.iloc[0] for s in range(16)])
R['rec'] = stats_block(y, x)
r0 = pd.read_csv('results_seedchk/gru158_seedchk_0.csv').RankIC.iloc[0]
say('  seed 0：本机记录 %.8f vs 服务器记录 %.8f，差 %+.1e' % (r0, x[0], r0 - x[0]))
R['rec']['d0'] = r0 - x[0]
say()
say('汇总（611 | 619 预测库 | 619 原始记录）')
for k, lab in (('my', '随机种子均值'), ('sy', '随机种子 SD'), ('mx', '0–15 均值'), ('sx', '0–15 SD'), ('ratio', 'SD 比'),
               ('lo', 'SD 比 CI 下'), ('hi', 'SD 比 CI 上'), ('pF', '方差比 F p'), ('bf', 'Brown–Forsythe p'), ('md', '均值差'),
               ('wp', 'Welch p'), ('cl', '均值差 CI 下'), ('ch', '均值差 CI 上'), ('mdd', '最小可检出差'), ('d0', 'seed 0 本机−服务器')):
    fmt = '%.2g' if k in ('pF', 'bf', 'wp', 'd0') else ('%.3f' if k in ('ratio', 'lo', 'hi') else '%+.5f')
    say('  %-18s ' % lab + ' | '.join(fmt % R[w][k] for w in ('611', '619', 'rec')))
open(os.path.join(OUT, 'seedchk_output.txt'), 'w', encoding='utf-8').write('\n'.join(LOG) + '\n')
print('写出 r3_out/seedchk_output.txt')
