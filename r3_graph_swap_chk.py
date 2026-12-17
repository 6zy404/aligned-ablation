"""推理时换图检验（台账 #38）的 611 / 619 天对照汇总（2026-10-10，611 天切换；只读 CPU 脚本）。
目的：graph_swap_test.py 在 w611/ 下以 MASTER_TEST_START=2020-07-01 经 r3_dualwin.py 运行一次，每次推理同时记下
  619 天（全部打分日）与 611 天两套 RankIC。本脚本按 graph_swap_test.py 的调用顺序（每个种子 9 次：真实图、
  打乱种子 42/1/2/3/4/5、随机图模型自身假图 42、随机图模型换真实图）还原成表，
  (1) 核对：619 天值与 MASTER/graph_swap_{U}.csv（2026-09-18 原运行）逐格比较；611 天值与 w611/graph_swap_{U}.csv
      （本次运行由 graph_swap_test.py 自己写出）逐格比较；
  (2) 用与 graph_swap_test.py 相同的统计量，并排给出 611 天与 619 天的台账 #38 全部数字。
输入：w611/dualwin_graph_swap_test_universe_{U}.csv、w611/graph_swap_{U}.csv、graph_swap_{U}.csv（619，原运行）。
窗口：611 天（正式口径）与 619 天（旧口径）并排，分块打印。
输出：r3_out/graph_swap_chk_output.txt（每次运行重写）、r3_out/graph_swap_chk_{U}.csv（逐种子 9 个成绩 × 两个窗口）。
用法：在 MASTER/ 下 python r3_graph_swap_chk.py
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(ROOT, 'r3_out')
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'graph_swap_chk_output.txt'), 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.write(s + '\n')
    out.flush()


SHUF = [42, 1, 2, 3, 4, 5]
COLS = ['real_graph'] + ['shuf%d' % k for k in SHUF] + ['rand_model_own42', 'rand_model_realgraph']

for U in ('csi300', 'csi800'):
    L = pd.read_csv(os.path.join(ROOT, 'w611', 'dualwin_graph_swap_test_universe_%s.csv' % U))
    assert len(L) == 16 * 9, len(L)
    assert (L.n_all == 619).all() and (L.n_win == 611).all() and (L.first_win == '2020-07-01').all() and (L.first_all == '2020-06-17').all()
    assert np.allclose(L.RIC_win, L.RIC_returned, rtol=0, atol=1e-12)
    T = {}
    for w, col in (('611', 'RIC_win'), ('619', 'RIC_all')):
        v = L[col].values.reshape(16, 9)
        T[w] = pd.DataFrame(v, columns=COLS).assign(seed=range(16))
    old = pd.read_csv(os.path.join(ROOT, 'graph_swap_%s.csv' % U))
    new = pd.read_csv(os.path.join(ROOT, 'w611', 'graph_swap_%s.csv' % U))
    say('\n==================== %s ====================' % U)
    say('核对：本次运行 619 天值 与 graph_swap_%s.csv（2026-09-18 原运行）逐格最大差 %.1e；'
        '611 天值 与 w611/graph_swap_%s.csv 逐格最大差 %.1e' % (
            U, np.abs(T['619'][COLS].values - old[COLS].values).max(), U, np.abs(T['611'][COLS].values - new[COLS].values).max()))
    assert np.abs(T['611'][COLS].values - new[COLS].values).max() < 1e-12
    pd.concat([T['611'].add_suffix('_611'), T['619'].add_suffix('_619')], axis=1).to_csv(
        os.path.join(OUTD, 'graph_swap_chk_%s.csv' % U), index=False)
    for w, lab in (('611', '611 天（2020-07-01..2022-12-30，正式口径）'), ('619', '619 天（旧口径，仅作对照）')):
        D = T[w]
        say('\n--- %s ---' % lab)
        say('真实图模型：自身真实图 RankIC 均值 %.5f；测试时换成假图后的变化（换图 − 真实图，16 个种子配对）' % D.real_graph.mean())
        means, lows, tps = [], [], []
        for k in SHUF:
            d = D['shuf%d' % k] - D.real_graph
            tp = stats.ttest_1samp(d, 0).pvalue
            means.append(d.mean()); lows.append(int((d < 0).sum())); tps.append(tp)
            say('  打乱种子 %2d：均值 %+.5f，SD %.5f，下降的种子 %2d/16，t p=%.2g，Wilcoxon p=%.2g' % (
                k, d.mean(), d.std(ddof=1), (d < 0).sum(), tp, stats.wilcoxon(d).pvalue))
        say('  六种假图汇总：均值 %+.5f ~ %+.5f，下降的种子 %d–%d/16，t p %.2g ~ %.2g' % (
            max(means), min(means), min(lows), max(lows), min(tps), max(tps)))
        M6 = D[['shuf%d' % k for k in SHUF]]
        say('  6 种假图之间：各种子上 6 个成绩的 SD 平均 %.5f（对比：真实图模型跨种子 SD %.5f）' % (
            M6.std(axis=1, ddof=1).mean(), D.real_graph.std(ddof=1)))
        d = D.rand_model_realgraph - D.rand_model_own42
        say('随机图模型：自身假图 RankIC 均值 %.5f；测试时换成真实图 − 自身假图 均值 %+.5f，SD %.5f，上升的种子 %d/16，t p=%.2g，Wilcoxon p=%.2g' % (
            D.rand_model_own42.mean(), d.mean(), d.std(ddof=1), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue))
out.close()
