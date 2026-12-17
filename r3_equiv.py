"""r3_equiv：对齐对照的置信区间与等效界（第三份审阅意见 08(iii)、台账 #47a、#49；2026-10-10）。
目的：把"无作用 / 不可区分"一类表述换成有界的陈述。对每个对齐对照（按种子配对）给出
  均值、SD、正差值种子数、t 检验 p、Wilcoxon p、95% CI、90% CI、TOST 能接受的最小对称等效界（= 90% CI 两端绝对值的较大者）、
  ±0.0005（及 ±0.001）下的 TOST p，以及各区间端点和最小等效界占"对齐图效应"（graph_gat_si − base，同一股票池）的百分比。
  对照：graph_gat_rand_si−base、base_ffn_si−base、graph_gat_fixed_si−base、graph_gat_fixed_si−graph_gat_rand_si、
        base_ind_si−base、base_dm−base、graph_gat_si−base；
  另给：不对齐的纯容量 base_ffn−base 的最小等效界；对齐减不对齐（graph_gat_si − graph_gat；补充打乱图与容量两组）的均值与 95% CI；
        纯容量_si − MASTER 的逐种子最小值（及种子号）、中位数、符号检验（#47a）。
  SWA − 最终权重（台账 #24）只有 619 天口径（SWA 平均权重未保存）：单列一块，读原文件
  backup_server/results_B/base_swa_*.csv 与 backup_server/results_csi300/base_*.csv，明确标注 619 天，等效界的分母也用 619 天的图效应。
输入：w611/backup_server/results_*/{tag}_{seed}.csv 的 RankIC（611 天）；逐种子用 preds/{U}_{tag}_daily.csv 的 611 天复算核对。
窗口：611 天（2020-07-01..2022-12-30）；SWA 块与末尾的复核块为 619 天，单独标注。
输出：r3_out/equiv_output.txt、r3_out/equiv.csv（611 天各对照）。
用法：在 MASTER/ 下 python r3_equiv.py（仅 CPU，几秒）。"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

START, NDAY, NS = '2020-07-01', 611, 16
DIRS = {'csi300': dict(base='results_csi300', graph_gat='results_B', graph_gat_rand='results_B',
                       graph_gat_si='results_SI300', graph_gat_rand_si='results_SI300',
                       base_ffn='results_E300', base_ffn_si='results_E300',
                       graph_gat_fixed_si='results_X300', base_ind_si='results_X300', base_dm='results_D300'),
        'csi800': dict(base='results_csi800', graph_gat='results_B800', graph_gat_rand='results_B800',
                       graph_gat_si='results_SI800', graph_gat_rand_si='results_SI800',
                       base_ffn='results_E800', base_ffn_si='results_E800',
                       graph_gat_fixed_si='results_X800', base_ind_si='results_X800', base_dm='results_D800')}
ALIGNED = [('graph_gat_rand_si', 'base'), ('base_ffn_si', 'base'), ('graph_gat_fixed_si', 'base'),
           ('graph_gat_fixed_si', 'graph_gat_rand_si'), ('base_ind_si', 'base'), ('base_dm', 'base'),
           ('graph_gat_si', 'base')]
os.makedirs('r3_out', exist_ok=True)
sys.stdout.reconfigure(encoding='utf-8')
out = open('r3_out/equiv_output.txt', 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()


def arm(U, tag, window=611, col='RankIC'):
    root = 'w611/backup_server' if window == 611 else 'backup_server'
    v = np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (root, DIRS[U][tag], tag, s))[col].iloc[0]) for s in range(NS)])
    d = pd.read_csv('preds/%s_%s_daily.csv' % (U, tag))
    assert sorted(d.seed.unique()) == list(range(NS)), (U, tag)
    if window == 611:
        d = d[d.date >= START]; g = d.groupby('seed')
        assert g.size().eq(NDAY).all() and g.date.min().eq(START).all(), (U, tag)
        mx = float(np.abs(g.RIC.mean().values - v).max()); assert mx < 1e-12, (U, tag, mx)
    else:
        g = d.groupby('seed'); assert g.size().eq(619).all(), (U, tag)
        mx = float(np.abs(g.RIC.mean().values - v).max()); assert mx < 1e-5, (U, tag, mx)
    return v


def summ(d, ge=None):
    n = len(d); m = d.mean(); sd = d.std(ddof=1); se = sd / np.sqrt(n)
    c95 = stats.t.interval(0.95, n - 1, m, se); c90 = stats.t.interval(0.90, n - 1, m, se)
    tost = lambda b: max(stats.t.sf((m + b) / se, n - 1), stats.t.cdf((m - b) / se, n - 1))
    r = dict(mean=m, sd=sd, pos=int((d > 0).sum()), p_t=stats.ttest_1samp(d, 0).pvalue, p_w=stats.wilcoxon(d).pvalue,
             ci95_lo=c95[0], ci95_hi=c95[1], ci90_lo=c90[0], ci90_hi=c90[1], tost_margin=max(abs(c90[0]), abs(c90[1])),
             tost_p_0005=tost(0.0005), tost_p_001=tost(0.001))
    if ge is not None:
        r.update(graph_eff=ge, **{k + '_pct': 100 * r[k] / ge for k in ('ci95_lo', 'ci95_hi', 'ci90_lo', 'ci90_hi', 'tost_margin')})
    return r


def line(name, r):
    s = ('  %-38s %+.5f  SD %.5f  %2d/16  t p=%#.2g  W p=%#.2g  95%%CI [%+.5f, %+.5f]  90%%CI [%+.5f, %+.5f]  '
         '最小等效界 %.5f  TOST p(±0.0005)=%#.2g  p(±0.001)=%#.2g') % (
        name, r['mean'], r['sd'], r['pos'], r['p_t'], r['p_w'], r['ci95_lo'], r['ci95_hi'], r['ci90_lo'], r['ci90_hi'],
        r['tost_margin'], r['tost_p_0005'], r['tost_p_001'])
    say(s)
    if 'graph_eff' in r:
        say('  %-38s 占图效应 %.5f 的百分比：95%%CI [%+.0f%%, %+.0f%%]  90%%CI [%+.0f%%, %+.0f%%]  最小等效界 %.0f%%' % (
            '', r['graph_eff'], r['ci95_lo_pct'], r['ci95_hi_pct'], r['ci90_lo_pct'], r['ci90_hi_pct'], r['tost_margin_pct']))


def block(U, window, rows=None):
    A = {t: arm(U, t, window) for t in DIRS[U]}
    ge = (A['graph_gat_si'] - A['base']).mean()
    say('[对齐对照，按种子配对；图效应 graph_gat_si − base = %+.5f]' % ge)
    for a, b in ALIGNED:
        r = summ(A[a] - A[b], ge); line('%s − %s' % (a, b), r)
        if rows is not None:
            rows.append(dict(universe=U, contrast='%s-%s' % (a, b), aligned=True, **r))
    say('[不对齐]')
    r = summ(A['base_ffn'] - A['base'], ge); line('base_ffn − base（不对齐）', r)
    if rows is not None:
        rows.append(dict(universe=U, contrast='base_ffn-base', aligned=False, **r))
    say('[对齐减不对齐（同一模块两种构造，按种子配对）]')
    for a, b in (('graph_gat_si', 'graph_gat'), ('graph_gat_rand_si', 'graph_gat_rand'), ('base_ffn_si', 'base_ffn')):
        d = A[a] - A[b]; r = summ(d)
        pwel = stats.ttest_ind(A[a], A[b], equal_var=False).pvalue
        say('  %-38s %+.5f  SD %.5f  t p=%#.2g  95%%CI [%+.5f, %+.5f]  （Welch p=%#.2g）' % (
            '%s − %s' % (a, b), r['mean'], r['sd'], r['p_t'], r['ci95_lo'], r['ci95_hi'], pwel))
        if rows is not None:
            rows.append(dict(universe=U, contrast='%s-%s' % (a, b), aligned=None, **r))
    d = A['base_ffn_si'] - A['base']; k = int(d.argmin())
    sgn = stats.binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue
    say('[#47a 纯容量_si − MASTER 逐种子] 均值 %+.5f  中位数 %+.5f  最小 %+.5f（种子 %d）  最大 %+.5f  正 %d/16  符号检验 p=%#.2g  '
        'Wilcoxon p=%#.2g  t p=%#.2g  去掉最小种子后 t p=%#.2g' % (
            d.mean(), np.median(d), d[k], k, d.max(), (d > 0).sum(), sgn, stats.wilcoxon(d).pvalue,
            stats.ttest_1samp(d, 0).pvalue, stats.ttest_1samp(np.delete(d, k), 0).pvalue))
    return ge


say('r3_equiv（2026-10-10）：对齐对照的置信区间与等效界。主窗口 611 天（%s 起），16 个种子，RankIC。' % START)
say('最小等效界 = TOST（α=0.05）能接受的最小对称界 = 90% CI 两端绝对值的较大者；p 值两位有效数字。')
ROWS = []
for U in ('csi300', 'csi800'):
    say('\n==================== %s（611 天）====================' % U.upper())
    block(U, 611, ROWS)
pd.DataFrame(ROWS).to_csv('r3_out/equiv.csv', index=False)

say('\n==================== SWA − 最终权重（台账 #24）：619 天口径（SWA 平均权重未保存，无 611 天数字）====================')
fin = np.array([float(pd.read_csv('backup_server/results_B/base_swa_%d.csv' % s).RankIC.iloc[0]) for s in range(NS)])
swa = np.array([float(pd.read_csv('backup_server/results_B/base_swa_%d.csv' % s).swa_RankIC.iloc[0]) for s in range(NS)])
b619 = np.array([float(pd.read_csv('backup_server/results_csi300/base_%d.csv' % s).RankIC.iloc[0]) for s in range(NS)])
assert np.abs(fin - b619).max() == 0.0, np.abs(fin - b619).max()      # base_swa 的最终权重与 results_csi300/base 逐位相同
ge619 = (arm('csi300', 'graph_gat_si', 619) - arm('csi300', 'base', 619)).mean()
say('  核对：base_swa 最终权重 RankIC 与 results_csi300/base 逐种子最大差 %.1g（619 天）' % np.abs(fin - b619).max())
line('[619] SWA − final（RankIC）', summ(swa - fin, ge619))
fic = np.array([float(pd.read_csv('backup_server/results_B/base_swa_%d.csv' % s).IC.iloc[0]) for s in range(NS)])
sic = np.array([float(pd.read_csv('backup_server/results_B/base_swa_%d.csv' % s).swa_IC.iloc[0]) for s in range(NS)])
line('[619] SWA − final（IC）', summ(sic - fic))
say('  （百分比的分母是 619 天的对齐图效应 %+.5f，不是 611 天的值）' % ge619)

say('\n==================== 619 天复核块（原服务器记录；只用于与 内部复核记录 对照，不得与 611 天数字混用）====================')
for U in ('csi300', 'csi800'):
    say('--- %s（619 天）---' % U.upper())
    block(U, 619)
say('\n输出：r3_out/equiv_output.txt、r3_out/equiv.csv')
out.close()
