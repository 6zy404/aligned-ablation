"""稳健性与经济意义补充（2026-09-22，回应审阅意见 3.3、3.4）：不需要重新训练，只用已存下的测试期预测。
读 ens_compare{,_csi800}_preds.npz（base/real/rand）与 ens_si{,_csi800}_preds.npz（real_si/rand_si），
以及 data/opensource/{U}_dl_test.pkl 的索引（取日期与股票代码；先核对长度与日切分与 npz 一致）。
（2026-10-10：在 w611/ 里运行时 npz 自带 dates/inst，改用它们取日期与代码，见下；611 天，首日 2020-07-01，123 期。）
（2026-10-12 第五轮（SPEC5 3.1）：最大回撤含初始净值 1，见 metrics()；在 w611/ 与 MASTER/ 下各重跑一次，r3_portfolio.py 的
  611 / 619 两块相位 0 核对分别读 w611/robust_metrics.csv 与 MASTER/robust_metrics.csv。改前版本见 scripts_bak_r5_1012/paper_robust.py。）
产出三块：
  一、分时段：按年度（2020 下半年 / 2021 / 2022）分别算逐日 RankIC 与简易回测年化超额，按种子配对比较。
  二、组合指标：每 5 个交易日一期、买入预测前 30 只等权，给出年化超额、夏普（对超额收益，按 252/5 期年化；
      论文表头 2026-10-12 起改称信息比率 IR，数值不变）、最大回撤（超额收益累乘，2026-10-12 起含初始净值 1）、
      单边换手率（与上一期持仓的变动比例）。
  三、成本敏感性：每期净超额 = 超额 − 2 × 单边成本率 × 换手率，成本取 0 / 5 / 10 / 20 个基点。
口径与 #36 #41 相同（不重叠取期、等权、不控换手）；先用预测重算单模型 RankIC 与结果文件核对（容差 2e-4）。
输出 robust_output.txt、robust_metrics.csv、robust_subperiod.csv。"""
import pickle, numpy as np, pandas as pd
from scipy import stats

K_TOP, STEP = 30, 5
R = 'backup_server'
out = open('robust_output.txt', 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

GROUPS = ('base', 'real', 'rand', 'real_si', 'rand_si')
REC = {'base': 'results_%s/base_%%d.csv', 'real': '%s/graph_gat_%%d.csv', 'rand': '%s/graph_gat_rand_%%d.csv',
       'real_si': 'results_SI%s/graph_gat_si_%%d.csv', 'rand_si': 'results_SI%s/graph_gat_rand_si_%%d.csv'}
met_rows, sub_rows = [], []
for U in ('csi300', 'csi800'):
    SUF = '' if U == 'csi300' else '_' + U
    RB = {'csi300': 'results_B', 'csi800': 'results_B800'}[U]
    say('\n==================== %s ====================' % U)
    z1, z2 = np.load('ens_compare%s_preds.npz' % SUF), np.load('ens_si%s_preds.npz' % SUF)
    labels, cut = z1['labels'], z1['cut']
    assert np.array_equal(cut, z2['cut'])
    P = {g: (z1[g] if g in z1 else z2[g]) for g in GROUPS}

    if 'dates' in z1.files and 'inst' in z1.files:
        # 2026-10-10：611 天镜像 w611/ 里的 npz 自带 dates [天数] 与 inst [样本数]（build_w611.py 写入，已切掉 06-17..06-30
        # 这 8 个回看补齐日），此时直接用它们取日期与股票代码，不读测试集 pickle（其索引仍是 619 天）。
        # MASTER/ 下原 npz 没有这两个键，仍走下面的原路径，619 天结果不变。
        assert np.array_equal(z1['dates'], z2['dates']) and np.array_equal(z1['inst'], z2['inst'])
        dates = np.asarray(z1['dates'])
        assert len(dates) == 611 and dates[0] == '2020-07-01' and len(cut) == 612, (len(dates), dates[0], len(cut))
        insts = np.asarray(z1['inst'])
        assert len(insts) == len(labels), (len(insts), len(labels))
        dts = pd.to_datetime(np.repeat(dates, np.diff(cut)))
    else:
        idx = pickle.load(open('data/opensource/%s_dl_test.pkl' % U, 'rb')).get_index()
        assert len(idx) == len(labels), (len(idx), len(labels))
        dts = pd.to_datetime(np.asarray(idx.get_level_values('datetime')))
        insts = np.asarray(idx.get_level_values('instrument'))
    days = list(zip(cut[:-1], cut[1:]))
    day_dt = pd.DatetimeIndex([dts[a] for a, _ in days])
    assert all(len(set(dts[a:b])) == 1 for a, b in days[:50]), '日切分与索引不一致'
    say('测试期 %s → %s，共 %d 个交易日，%d 条样本' % (day_dt[0].date(), day_dt[-1].date(), len(days), len(labels)))

    LR = []
    for a, b in days:
        y = labels[a:b]; v = ~np.isnan(y); LR.append((v, stats.rankdata(y[v])))
    def daily_ric(p):
        return np.array([np.corrcoef(stats.rankdata(p[a:b][v]), ly)[0, 1] for (a, b), (v, ly) in zip(days, LR)])
    D = {g: np.array([daily_ric(P[g][s]) for s in range(16)]) for g in GROUPS}   # [16, 619]
    for g in GROUPS:
        path = (REC[g] % U if g == 'base' else REC[g] % (RB if g in ('real', 'rand') else U[3:]))
        mx = max(abs(D[g][s].mean() - float(pd.read_csv('%s/%s' % (R, path % s)).RankIC.iloc[0])) for s in range(16))
        assert mx < 2e-4, (U, g, mx)
    say('五组共 80 个单模型的逐日重算 RankIC 与记录一致（最大差 < 2e-4）')

    # ---------- 组合指标 ----------
    pick = days[::STEP]
    def series(pred):
        """每期：超额收益、单边换手率。"""
        ex, tv, prev = [], [], None
        for a, b in pick:   # 2026-09-24 修正前视：先在全部股票里选前 K 只，选中后收益缺失的按全池均值计（审计清单 #44）
            y, p, ins = labels[a:b], pred[a:b], insts[a:b]
            if np.isnan(y).all(): continue
            mu = np.nanmean(y)
            top = np.argsort(-p)[:K_TOP]
            ex.append(np.where(np.isnan(y[top]), mu, y[top]).mean() - mu)
            cur = set(ins[top])
            tv.append(1.0 if prev is None else len(cur - prev) / K_TOP)
            prev = cur
        return np.array(ex), np.array(tv)
    PER_YEAR = 252 / STEP
    def metrics(ex, tv):
        n = len(ex)
        ann = float(np.prod(1 + ex) ** (PER_YEAR / n) - 1)
        shp = float(ex.mean() / ex.std(ddof=1) * np.sqrt(PER_YEAR))
        # 2026-10-12 第五轮（SPEC5 3.1，台账 #61）：最大回撤含初始净值 1（标准口径）；原为 eq = np.cumprod(1 + ex)，首期为负时漏算
        #   首期回撤（611 天相位 0 只有 CSI800 MASTER 一格由 −10.61% 变为约 −10.68%）。写法与 r3_portfolio.metrics 一致。
        eq = np.concatenate(([1.0], np.cumprod(1 + ex))); dd = float((eq / np.maximum.accumulate(eq) - 1).min())
        net = {}
        for bps in (0, 5, 10, 20):
            e2 = ex - 2 * (bps / 1e4) * tv
            net[bps] = float(np.prod(1 + e2) ** (PER_YEAR / n) - 1)
        return ann, shp, dd, float(tv[1:].mean()), net
    say('\n--- 组合指标（每 %d 日一期，前 %d 只等权，%d 期）---' % (STEP, K_TOP, len(pick)))
    say('%-8s %12s %8s %9s %9s %10s %10s %10s' % ('组', '年化超额', '夏普', '最大回撤', '单边换手', '净5bp', '净10bp', '净20bp'))
    M = {}
    for g in GROUPS:
        rows = [metrics(*series(P[g][s])) for s in range(16)]
        M[g] = dict(ann=np.array([r[0] for r in rows]), shp=np.array([r[1] for r in rows]),
                    dd=np.array([r[2] for r in rows]), tv=np.array([r[3] for r in rows]),
                    **{'net%d' % b: np.array([r[4][b] for r in rows]) for b in (0, 5, 10, 20)})
        say('%-8s %11.2f%% %8.2f %8.1f%% %8.1f%% %9.2f%% %9.2f%% %9.2f%%' % (
            g, 100 * M[g]['ann'].mean(), M[g]['shp'].mean(), 100 * M[g]['dd'].mean(), 100 * M[g]['tv'].mean(),
            100 * M[g]['net5'].mean(), 100 * M[g]['net10'].mean(), 100 * M[g]['net20'].mean()))
        met_rows += [dict(universe=U, group=g, seed=s, **{k: M[g][k][s] for k in M[g]}) for s in range(16)]
    say('\n--- 配对比较（逐种子，n=16）---')
    for a, b in (('real_si', 'base'), ('real', 'rand'), ('real_si', 'rand_si')):
        for k, nm, pct in (('ann', '年化超额', True), ('shp', '夏普', False), ('tv', '单边换手', True),
                           ('net10', '净超额(10bp)', True), ('net20', '净超额(20bp)', True)):
            d = M[a][k] - M[b][k]
            say('  %-9s − %-9s %-12s %+8.2f%s  更优 %2d/16  t p=%.2g' % (
                a, b, nm, 100 * d.mean() if pct else d.mean(), ' pp' if pct else '   ', (d > 0).sum(),
                stats.ttest_1samp(d, 0).pvalue))

    # ---------- 分时段 ----------
    say('\n--- 分时段（按年度）---')
    yrs = sorted(set(day_dt.year))
    say('%-6s %5s %14s %14s %14s %14s' % ('年度', '天数', 'RankIC base', 'RankIC real_si', '真_si−base', '年化超额差 pp'))
    for y in yrs:
        sel = np.flatnonzero(day_dt.year == y)
        pk = [days[i] for i in sel[::STEP]]
        def ann_y(pred):
            ex = []
            for a, b in pk:   # 同上：先选后看收益，缺失按全池均值计
                yy, p = labels[a:b], pred[a:b]
                if np.isnan(yy).all(): continue
                mu = np.nanmean(yy); yt = yy[np.argsort(-p)[:K_TOP]]
                ex.append(np.where(np.isnan(yt), mu, yt).mean() - mu)
            return float(np.prod(1 + np.asarray(ex)) ** (PER_YEAR / len(ex)) - 1)
        ric_b, ric_s = D['base'][:, sel].mean(1), D['real_si'][:, sel].mean(1)
        bt_b = np.array([ann_y(P['base'][s]) for s in range(16)])
        bt_s = np.array([ann_y(P['real_si'][s]) for s in range(16)])
        dr, db = ric_s - ric_b, bt_s - bt_b
        say('%-6d %5d %14.5f %14.5f  %+.5f (%2d/16, p=%.2g) %+7.2f (%2d/16, p=%.2g)' % (
            y, len(sel), ric_b.mean(), ric_s.mean(), dr.mean(), (dr > 0).sum(), stats.ttest_1samp(dr, 0).pvalue,
            100 * db.mean(), (db > 0).sum(), stats.ttest_1samp(db, 0).pvalue))
        sub_rows.append(dict(universe=U, year=y, days=len(sel), ric_base=ric_b.mean(), ric_real_si=ric_s.mean(),
                             d_ric=dr.mean(), d_ric_p=stats.ttest_1samp(dr, 0).pvalue, ann_base=bt_b.mean(),
                             ann_real_si=bt_s.mean(), d_ann=db.mean(), d_ann_p=stats.ttest_1samp(db, 0).pvalue))
pd.DataFrame(met_rows).to_csv('robust_metrics.csv', index=False)
pd.DataFrame(sub_rows).to_csv('robust_subperiod.csv', index=False)
say('\n逐种子明细写入 robust_metrics.csv，分时段写入 robust_subperiod.csv')
out.close()
