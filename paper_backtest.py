"""简易组合回测（两个方向共用，近似口径）：IC 上的差别在组合收益上有多大。
数据：ens_compare{,_csi800}_preds.npz（ens_compare.py 存下的测试期预测与标签）。
口径与局限（论文里必须写明）：
  · 标签是 5 日收益率 (c_{t+5}−c_{t+1})/c_{t+1}，数据里没有逐日价格，所以只能按 5 日一期、不重叠地取（每 5 个交易日取一次）；
  · 每期按预测排名买入前 K 只、等权持有 5 日；超额 = 前 K 只平均收益 − 当期全池平均收益；
  · **不含交易成本、不含涨跌停与停牌限制、不做换手率控制**，因此只能说明「量级」，不能当作可实现收益。
先核对：用预测重算的单模型 RankIC 必须与结果文件记录一致（容差 2e-4）。
输出 backtest_output.txt、backtest.csv（逐种子逐组），并打印配对比较。"""
import numpy as np, pandas as pd
from scipy import stats

K, STEP = 30, 5
R = 'backup_server'
out = open('backtest_output.txt', 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
say('简易组合回测：每 %d 个交易日取一期（不重叠），每期买入预测前 %d 只等权持有，超额 = 前 %d 只均值 − 全池均值' % (STEP, K, K))
say('不含交易成本与交易限制，仅用于判断量级\n')

rows = []
for U, npz, rb in (('csi300', 'ens_compare_preds.npz', 'results_B'), ('csi800', 'ens_compare_csi800_preds.npz', 'results_B800')):
    z = np.load(npz)
    labels, cut = z['labels'], z['cut']
    days = list(zip(cut[:-1], cut[1:]))
    pick = days[::STEP]
    say('=== %s：测试期 %d 个交易日 → 取 %d 期（每 %d 日一期）===' % (U, len(days), len(pick), STEP))
    # 核对：用预测重算 RankIC 与结果文件一致
    rec = {'base': '%s/results_%s/base_%%d.csv' % (R, U), 'real': '%s/%s/graph_gat_%%d.csv' % (R, rb),
           'rand': '%s/%s/graph_gat_rand_%%d.csv' % (R, rb)}
    for g in ('base', 'real', 'rand'):
        P = z[g]
        ric = []
        for s in range(16):
            v = []
            for a, b in days:
                y = labels[a:b]; m = ~np.isnan(y)
                v.append(np.corrcoef(stats.rankdata(P[s][a:b][m]), stats.rankdata(y[m]))[0, 1])
            ric.append(np.mean(v))
        mx = max(abs(ric[s] - float(pd.read_csv(rec[g] % s).RankIC.iloc[0])) for s in range(16))
        assert mx < 2e-4, ('%s %s 重算 RankIC 与记录不符 %.2e' % (U, g, mx))
        say('  %-4s 单模型 RankIC 重算与记录最大差 %.1e（通过）' % (g, mx))

    def perf(pred):
        """返回 (年化超额, 年化前 K 只收益, 胜率)：pred 为整个测试期的预测向量。"""
        # 2026-09-24 修正前视：先在当天全部股票里选前 K 只，再看收益；选中后收益缺失（停牌、退市等）的按全池均值计，
        # 即该只持仓不产生超额。原口径先剔除未来收益缺失的股票再选，等于提前知道谁会停牌（审计清单 #44）。
        ex, tot = [], []
        for a, b in pick:
            y, pp = labels[a:b], pred[a:b]
            if np.isnan(y).all(): continue
            mu = np.nanmean(y)
            yt = y[np.argsort(-pp)[:K]]
            top = np.where(np.isnan(yt), mu, yt)
            ex.append(top.mean() - mu); tot.append(top.mean())
        n = len(ex); per_year = 252 / STEP
        ann = lambda v: float(np.prod(1 + np.asarray(v)) ** (per_year / n) - 1)
        return ann(ex), ann(tot), float(np.mean(np.asarray(ex) > 0))

    res = {}
    for g in ('base', 'real', 'rand'):
        P = z[g]
        single = np.array([perf(P[s])[0] for s in range(16)])
        ens_ex, ens_tot, ens_win = perf(P.mean(0))
        res[g] = single
        rows += [dict(universe=U, group=g, seed=s, ann_excess=single[s]) for s in range(16)]
        rows.append(dict(universe=U, group=g, seed='ens16', ann_excess=ens_ex))
        say('  %-4s 逐种子年化超额 %.2f%% ± %.2f%%（最差 %.2f%%，最好 %.2f%%）｜16 模型集成 %.2f%%（前 %d 只年化 %.2f%%，胜率 %.0f%%）' % (
            g, 100 * single.mean(), 100 * single.std(ddof=1), 100 * single.min(), 100 * single.max(), 100 * ens_ex, K, 100 * ens_tot, 100 * ens_win))
    for a, b in (('real', 'rand'), ('real', 'base'), ('rand', 'base')):
        d = res[a] - res[b]
        say('  %s − %s：年化超额差 %+.2f%%，更优 %d/16，配对 t p=%.2g' % (a, b, 100 * d.mean(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue))
    say('')
pd.DataFrame(rows).to_csv('backtest.csv', index=False)
say('逐种子明细写入 backtest.csv')
out.close()
