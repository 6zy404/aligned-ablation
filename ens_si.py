"""共享初始化模型的集成与简易回测（2026-09-20，台账 #41）：#40 的「真实图_si − MASTER」在集成和组合收益层面是否仍在。
口径与 ens_compare.py（#32 #35）、paper_backtest.py（#36）完全相同：
  · 集成：同一组种子下各组预测取平均；k=1、2（穷举 120）、4/8（各 300 组随机，rng 种子 0）、16；互不重叠分组 2000 次；k=16 集成之间逐日 DM-HAC（lag 5）。
  · 回测：每 5 个交易日一期（不重叠），买入预测前 30 只等权，超额 = 前 30 只均值 − 全池均值，年化；不含成本与交易限制。
步骤：
  1. 本机 GPU 加载 real_si / rand_si 各 16 个权重预测测试集；单模型 RankIC 必须与结果文件记录一致（容差 2e-4），否则停止。
  2. base / real / rand 的预测直接读 ens_compare{,_csi800}_preds.npz（已核对过，#32 #35），并确认两份文件的标签与日期切分完全相同。
输出 ens_si_output.txt、ens_si.csv（集成）、ens_si_backtest.csv（回测），预测存 ens_si{,_csi800}_preds.npz。
2026-10-10（第三份审阅，主口径改为 611 天）：若当前目录的 ens_compare{,_csi800}_preds.npz 带 dates 键（build_w611.py
生成的 w611/ 镜像，2020-07-01..2022-12-30 共 611 天），real_si / rand_si 直接读同目录的 ens_si{,_csi800}_preds.npz，
不推理、不读测试集 pkl、不重存 npz；断言两份文件都是 611 天、首日 2020-07-01、日期 / 切分 / 标签相同；
五组每个单模型的 RankIC 与 w611 结果文件逐个核对（容差 2e-6）。回测方法不变：days[::5] 在 611 天上即从首个测试日
2020-07-01 起每 5 个交易日调仓一次，共 123 期（619 天时为 124 期）。随机数种子不变。在 MASTER/ 下对原文件运行时行为不变。
用法：cd w611 && python ../ens_si.py"""
import pickle, itertools, sys, numpy as np, pandas as pd, torch
from scipy import stats
from master import MASTERModel
from industry_graph import IndustryGraph

K_TOP, STEP = 30, 5
M, R = 'backup_server/model', 'backup_server'
out = open('ens_si_output.txt', 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
def dm_p(d, L=5):
    T = len(d); e = d - d.mean()
    lrv = e @ e / T + 2 * sum((1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T for l in range(1, L + 1))
    return 2 * stats.norm.sf(abs(d.mean() / np.sqrt(lrv / T)))

ens_rows, bt_rows = [], []
for U in ('csi300', 'csi800'):
    SUF = '' if U == 'csi300' else '_' + U
    BETA = {'csi300': 5, 'csi800': 2}[U]
    say('\n==================== %s ====================' % U)
    old = np.load('ens_compare%s_preds.npz' % SUF)
    P = {g: old[g] for g in ('base', 'real', 'rand')}
    labels, cut = old['labels'], old['cut']
    days = list(zip(cut[:-1], cut[1:]))
    W611 = 'dates' in old.files   # 2026-10-10：带 dates 键的预测文件只存在于 w611/ 镜像 → 611 天模式
    if W611:
        dates = old['dates']; zsi = np.load('ens_si%s_preds.npz' % SUF)
        assert len(dates) == 611 and dates[0] == '2020-07-01' and dates[-1] == '2022-12-30', (U, len(dates), dates[0], dates[-1])
        assert len(cut) == 612 and cut[0] == 0 and cut[-1] == len(labels), (U, len(cut), cut[-1], len(labels))
        assert 'dates' in zsi.files and np.array_equal(zsi['dates'], dates), (U, 'ens_si 日期与 ens_compare 不一致')
        assert np.array_equal(zsi['cut'], cut) and np.array_equal(zsi['labels'], labels, equal_nan=True), (U, 'ens_si 切分/标签与 ens_compare 不一致')
        say('611 天模式：读 ens_compare%s_preds.npz 与 ens_si%s_preds.npz（%d 天，%s..%s），不推理、不重存' % (SUF, SUF, len(dates), dates[0], dates[-1]))

    dl = None if W611 else pickle.load(open('data/opensource/%s_dl_test.pkl' % U, 'rb'))
    new = {}
    for g, shuf, tag in (('real_si', None, 'graph_gat_si'), ('rand_si', 42, 'graph_gat_rand_si')):
        if W611:   # 2026-10-10：单模型与 w611 结果文件的核对放到下面 ric 定义之后
            new[g] = zsi[g].astype(np.float64); assert new[g].shape == (16, len(labels)), (U, g, new[g].shape)
            continue
        ig = IndustryGraph('industry_raw.csv', level=1, shuffle_seed=shuf)
        preds_g, mx = [], 0.0
        for s in range(16):
            m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=BETA,
                            gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                            train_stop_loss_thred=0.95, save_path='model', save_prefix='x', industry_graph=ig,
                            graph_kwargs=dict(row_normalize=False, self_loop=False), use_graph=True, graph_mode='gat', gate_init=0.1)
            m.load_param('%s/%s_opensource_%s_%d.pkl' % (M, U, tag, s))
            pr, met = m.predict(dl)
            rec = float(pd.read_csv('%s/results_SI%s/%s_%d.csv' % (R, U[3:], tag, s)).RankIC.iloc[0])
            if abs(met['RIC'] - rec) > 2e-4:
                say('**%s %s seed %d RankIC %.6f 与记录 %.6f 不符，停止**' % (U, g, s, met['RIC'], rec)); sys.exit(1)
            mx = max(mx, abs(met['RIC'] - rec))
            if s == 0:   # 与旧预测文件的样本顺序一致：日期切分与标签相同
                dt = np.asarray(pr.index.get_level_values('datetime'))
                c2 = np.flatnonzero(np.r_[True, dt[1:] != dt[:-1], True])
                assert np.array_equal(c2, cut), '日期切分与 ens_compare 不一致'
            preds_g.append(pr.values.astype(np.float64))
            del m; torch.cuda.empty_cache()
        new[g] = np.vstack(preds_g)
        say('%-7s 16 个单模型重算与记录最大差 %.1e（通过）' % (g, mx))
    P.update(new)
    if not W611:   # 2026-10-10：611 天模式不重存 npz
        np.savez_compressed('ens_si%s_preds.npz' % SUF, labels=labels, cut=cut, **new)

    LR = []
    for a, b in days:
        y = labels[a:b]; v = ~np.isnan(y); LR.append((v, stats.rankdata(y[v])))
    def daily_ric(p):
        return np.array([np.corrcoef(stats.rankdata(p[a:b][v]), ly)[0, 1] for (a, b), (v, ly) in zip(days, LR)])
    ric = lambda p: daily_ric(p).mean()
    if W611:   # 2026-10-10：real_si / rand_si 没有经过 predict()，与 w611 结果文件逐个核对（容差 2e-6）
        for g, tag in (('real_si', 'graph_gat_si'), ('rand_si', 'graph_gat_rand_si')):
            mx = max(abs(ric(P[g][s]) - float(pd.read_csv('%s/results_SI%s/%s_%d.csv' % (R, U[3:], tag, s)).RankIC.iloc[0])) for s in range(16))
            assert mx < 2e-6, (U, g, mx)
            say('%-7s 16 个单模型（611 天）与 w611 记录最大差 %.1e（通过，容差 2e-6）' % (g, mx))
    for g in ('base', 'real', 'rand'):   # 旧预测再核对一次
        mx = max(abs(ric(P[g][s]) - float(pd.read_csv(f).RankIC.iloc[0])) for s, f in
                 enumerate([('%s/results_%s/base_%d.csv' % (R, U, s)) if g == 'base' else
                            ('%s/%s/graph_gat%s_%d.csv' % (R, 'results_B' if U == 'csi300' else 'results_B800', '' if g == 'real' else '_rand', s))
                            for s in range(16)]))
        assert mx < (2e-6 if W611 else 2e-4), (U, g, mx)   # 2026-10-10：611 天模式收紧到 2e-6（2e-4 分不清 619/611 的单个种子）
        if W611: say('%-7s 16 个单模型（611 天）与 w611 记录最大差 %.1e（通过，容差 2e-6）' % (g, mx))

    G = ('base', 'real_si', 'rand_si', 'real', 'rand')
    PAIRS = (('real_si', 'base'), ('rand_si', 'base'), ('real_si', 'rand_si'), ('real', 'base'))
    say('\n--- 配对集成（各组用同一组种子）---')
    rng = np.random.default_rng(0); SEEDS = list(range(16))
    for k in (1, 2, 4, 8, 16):
        subs = ([[s] for s in SEEDS] if k == 1 else [list(c) for c in itertools.combinations(SEEDS, 2)] if k == 2
                else [SEEDS] if k == 16 else [sorted(rng.choice(SEEDS, k, replace=False)) for _ in range(300)])
        v = {g: np.array([ric(P[g][s].mean(0)) for s in subs]) for g in G}
        for i, s in enumerate(subs): ens_rows.append(dict(universe=U, k=k, seeds=' '.join(map(str, s)), **{g: v[g][i] for g in G}))
        say('k=%-2d（%3d 组） ' % (k, len(subs)) + '，'.join('%s %.5f' % (g, v[g].mean()) for g in G) + ' | ' +
            '，'.join('%s−%s %+.5f（>0 %.0f%%）' % (a, b, (v[a] - v[b]).mean(), 100 * ((v[a] - v[b]) > 0).mean()) for a, b in PAIRS))
    say('\n--- 互不重叠种子分组（2000 次随机划分）---')
    for k, ngrp in ((8, 2), (4, 4)):
        for a, b in PAIRS:
            cnt, dd_all = 0, []
            for _ in range(2000):
                perm = rng.permutation(SEEDS); grp = [perm[i * k:(i + 1) * k] for i in range(ngrp)]
                dd = [ric(P[a][gs].mean(0)) - ric(P[b][gs].mean(0)) for gs in grp]; dd_all += dd; cnt += all(x > 0 for x in dd)
            say('  k=%d × %d 组 %s−%s：平均 %+.5f；各组全部 >0 的划分占 %.1f%%' % (k, ngrp, a, b, np.mean(dd_all), 100 * cnt / 2000))
    say('\n--- k=16 集成之间逐日 DM-HAC（lag 5）---')
    E = {g: daily_ric(P[g].mean(0)) for g in G}
    for a, b in PAIRS:
        dd = E[a] - E[b]
        say('  %s−%s：逐日均值 %+.5f，更优 %d/%d 天，DM-HAC p=%.3g' % (a, b, dd.mean(), (dd > 0).sum(), len(dd), dm_p(dd)))

    say('\n--- 简易组合回测（每 %d 日一期，前 %d 只等权，不含成本）---' % (STEP, K_TOP))
    pick = days[::STEP]
    if W611:   # 2026-10-10：611 天上从 2020-07-01 起每 5 日调仓，共 123 期
        assert len(pick) == 123 and pick[0][0] == 0, (U, len(pick))
        say('  611 天：调仓 %d 期，首期 %s，末期 %s' % (len(pick), dates[0], dates[(len(pick) - 1) * STEP]))
    def perf(pred):
        ex = []
        for a, b in pick:   # 2026-09-24 修正前视：先选前 K 只，选中后收益缺失的按全池均值计（审计清单 #44）
            y, pp = labels[a:b], pred[a:b]
            if np.isnan(y).all(): continue
            mu = np.nanmean(y); yt = y[np.argsort(-pp)[:K_TOP]]
            ex.append(np.where(np.isnan(yt), mu, yt).mean() - mu)
        return float(np.prod(1 + np.asarray(ex)) ** ((252 / STEP) / len(ex)) - 1)
    res = {}
    for g in G:
        single = np.array([perf(P[g][s]) for s in range(16)]); res[g] = single; ens = perf(P[g].mean(0))
        bt_rows += [dict(universe=U, group=g, seed=s, ann_excess=single[s]) for s in range(16)] + [dict(universe=U, group=g, seed='ens16', ann_excess=ens)]
        say('  %-7s 逐种子年化超额 %.2f%% ± %.2f%%（%.2f%% ~ %.2f%%）｜16 模型集成 %.2f%%' % (
            g, 100 * single.mean(), 100 * single.std(ddof=1), 100 * single.min(), 100 * single.max(), 100 * ens))
    for a, b in PAIRS:
        d = res[a] - res[b]
        say('  %s − %s：年化超额差 %+.2f pp，更优 %d/16，配对 t p=%.2g，Wilcoxon p=%.2g，差值 SD %.2f pp' % (
            a, b, 100 * d.mean(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue, 100 * d.std(ddof=1)))
pd.DataFrame(ens_rows).to_csv('ens_si.csv', index=False)
pd.DataFrame(bt_rows).to_csv('ens_si_backtest.csv', index=False)
out.close()
