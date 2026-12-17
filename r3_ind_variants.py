"""行业指示分支的变体推理（2026-10-10，第三份审阅意见 06a；移植自 内部复核记录、
p06x_verify.py 的推理部分、p06x_quarters.py 的季度拆分与 p06d_emb_drift.py，窗口改为 611 天）。
目的：行业指示分支（base_ind_si）− MASTER（base）按种子配对的对比，以 2021-07-30 申万切换为界分切换前 / 切换后，
  并对指示分支做三种变体，检验劣势是否来自 2021 版新代码 74–77 那 4 个从未训练过的 embedding 行：
  V0  原样（按时点标签、原 embedding），必须复现记录的 RankIC；
  V1  未训练的 74–77 行置零（这些股票不加行业偏移）；
  V4  切换后的标签冻结为 2021-07-29 的代码（当天无标签的股票用自己的标签；未训练行置零）；
  SUB 两组都只在标签训练过的股票上算 RankIC（用 V0 与 MASTER 的预测）。
  另报：季度拆分（重点 2021Q3、2021Q4）、按年拆分、种子平均逐日差的 HAC 检验、逐日差的跨种子相关、
  未训练标签占测试股票日的比例、门控值；以及官方 predict() 路径对两个种子的逐日核对（p06x_verify）；
  embedding 行训练前后位移（p06d_emb_drift，CPU 按 shared_init 重建初值，与窗口无关）。
做法：测试集按天只读一遍，每天把 48 个模型（指示分支 16 + 置零版 16 + MASTER 16）各前向一次；前向与
  SequenceModel.predict 相同（model(feature.float(), None[, ind=...])，V0 的行业下标取自 IndustryGraph.index_for）。
输入：backup_server/model/{U}_opensource_base_ind_si_{s}.pkl、{U}_opensource_base_{s}.pkl（s=0..15）；
  data/opensource/{U}_dl_test.pkl；industry_raw.csv；核对用 w611/backup_server/results_X{300,800}/base_ind_si_*.csv、
  w611/backup_server/results_{U}/base_*.csv（611 天记录，容差 2e-6），backup_server/ 下同名文件（619 天记录），
  preds/{U}_base_ind_si_daily.csv、preds/{U}_base_daily.csv（逐日）。
窗口：默认 611 天（2020-07-01..2022-12-30；切换前 2020-07-01..2021-07-29，切换后 2021-07-30..2022-12-30）；
  619 天（含 06-17..06-30）的结果单列一块，仅作与旧数字对照。
输出：r3_out/ind_variants_output.txt（每次运行重写），r3_out/ind_variants_{U}_daily.csv（逐种子逐日 RankIC）。
用法：在 MASTER/ 下 python r3_ind_variants.py [csi300] [csi800]（默认两池；需 GPU）
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from base_model import calc_ic  # noqa: E402
from industry_graph import IndustryGraph  # noqa: E402
from master import MASTERModel  # noqa: E402

UNIS = sys.argv[1:] or ['csi300', 'csi800']
assert all(u in ('csi300', 'csi800') for u in UNIS), UNIS
T0, SWITCH, FREEZE = '2020-07-01', '2021-07-30', '2021-07-29'
CHECK_SEEDS = (3, 11)          # 官方 predict() 路径逐日核对的种子（与第二核查者相同）
OUTD = os.environ.get('R3_OUTD') or os.path.join(ROOT, 'r3_out')     # R3_OUTD 只在自测时用来改写输出目录
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'ind_variants_output.txt'), 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.write(s + '\n')
    out.flush()


def hac_p(x, L=5):
    """均值的 Newey-West（Bartlett 核）HAC 检验，与 p06c_ind_prepost.py / p06x_quarters.py 相同。"""
    x = np.asarray(x, dtype=float)
    T = len(x)
    e = x - x.mean()
    lrv = e @ e / T + 2 * sum((1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T for l in range(1, L + 1))
    return 2 * stats.norm.sf(abs(x.mean() / np.sqrt(lrv / T)))


ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)
NI = ig.n_industries
UNSEEN = ['74', '75', '76', '77']      # 2021 版新代码；p06a 已核实两池训练期从未出现，下面 embedding 位移再核一次
UNSEEN_IDX = [ig.vocab[l] for l in UNSEEN]
W = os.path.join('backup_server', 'model')
say('r3_ind_variants.py 运行于 %s；窗口 611 天（>= %s），切换日 %s，冻结日 %s；619 天单列' % (
    time.strftime('%Y-%m-%d %H:%M:%S'), T0, SWITCH, FREEZE))

for U in UNIS:
    t_start = time.time()
    BETA = {'csi300': 5, 'csi800': 2}[U]
    sfx = U[3:]
    dl = pickle.load(open(os.path.join('data', 'opensource', '%s_dl_test.pkl' % U), 'rb'))
    CFG = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=BETA,
               gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
               train_stop_loss_thred=0.95, save_path='.', save_prefix='x')
    ind_m, ind_z, base_m, gates = [], [], [], []
    for s in range(16):
        m = MASTERModel(use_graph=False, industry_embed=True, industry_graph=ig, **CFG)
        m.load_param(os.path.join(W, '%s_opensource_base_ind_si_%d.pkl' % (U, s)))
        m.model.eval()
        gates.append(float(m.model.ind_embed.gate.item()))
        mz = MASTERModel(use_graph=False, industry_embed=True, industry_graph=ig, **CFG)
        mz.load_param(os.path.join(W, '%s_opensource_base_ind_si_%d.pkl' % (U, s)))
        mz.model.eval()
        with torch.no_grad():
            mz.model.ind_embed.emb.weight[UNSEEN_IDX] = 0.0
        b = MASTERModel(use_graph=False, **CFG)
        b.load_param(os.path.join(W, '%s_opensource_base_%d.pkl' % (U, s)))
        b.model.eval()
        ind_m.append(m)
        ind_z.append(mz)
        base_m.append(b)
    dev = ind_m[0].device
    DAILY = os.path.join(OUTD, 'ind_variants_%s_daily.csv' % U)
    if os.environ.get('R3_REUSE_DAILY') == '1' and os.path.exists(DAILY):
        # 只重做汇总（例如改了打印格式）时用：读回上次推理写下的逐日结果，不重新推理（官方 predict() 核对照做）
        D = pd.read_csv(DAILY, dtype={'date': str})
        say('（%s：R3_REUSE_DAILY=1，复用已有逐日结果 %s，未重新推理，也不做官方 predict() 核对）' % (U, DAILY))
        REUSED = True
    else:
        L = ind_m[0]._init_data_loader(dl, shuffle=False, drop_last=False)
        sp = L.sampler
        rows = []
        for k, data in enumerate(L):
            data = torch.squeeze(data, dim=0)
            feature = data[:, :, 0:-1].to(dev)
            lab = data[:, -1, -1].detach().numpy()
            insts, date = sp.day_insts[k], sp.day_dates[k]
            ds = str(date)[:10]
            t0 = ig.index_for(insts, date, device=dev)            # 与 _ind_for_batch 相同的官方路径
            idx0 = t0.cpu().numpy()
            if ds >= SWITCH:
                labs = ig.industry_of(insts, pd.Timestamp(date))
                fl = ig.industry_of(insts, pd.Timestamp(FREEZE))
                fl = [f if f is not None else l for f, l in zip(fl, labs)]
                idx4 = np.array([NI if l is None else ig.vocab[l] for l in fl], dtype=np.int64)
            else:
                idx4 = idx0.copy()
            t4 = torch.from_numpy(idx4).to(dev)
            seen = ~np.isin(idx0, UNSEEN_IDX)
            with torch.no_grad():
                for s in range(16):
                    p_b = base_m[s].model(feature.float(), None).detach().cpu().numpy()
                    p0 = ind_m[s].model(feature.float(), None, ind=t0).detach().cpu().numpy()
                    p1 = ind_z[s].model(feature.float(), None, ind=t0).detach().cpu().numpy()
                    p4 = ind_z[s].model(feature.float(), None, ind=t4).detach().cpu().numpy()
                    r = dict(seed=s, day=k, date=ds, post=int(ds >= SWITCH), n=len(lab), n_unseen=int((~seen).sum()),
                             n_relab=int((idx4 != idx0).sum()),
                             base=calc_ic(p_b, lab)[1], v0=calc_ic(p0, lab)[1], v1=calc_ic(p1, lab)[1], v4=calc_ic(p4, lab)[1])
                    if (~seen).any():
                        r['base_sub'] = calc_ic(p_b[seen], lab[seen])[1]
                        r['v0_sub'] = calc_ic(p0[seen], lab[seen])[1]
                    else:
                        r['base_sub'] = r['base']
                        r['v0_sub'] = r['v0']
                    rows.append(r)
            if k % 100 == 0:
                print('  %s day %d/%d %s  %.0fs' % (U, k, len(sp.day_dates), ds, time.time() - t_start), flush=True)
        D = pd.DataFrame(rows)
        D.to_csv(DAILY, index=False)
        REUSED = False
    del ind_z
    dates = sorted(D.date.unique())
    assert len(dates) == 619 and dates[8] == T0, (len(dates), dates[:9])
    D611 = D[D.date >= T0].copy()
    assert D611.date.nunique() == 611 and D611.date.min() == T0

    say('\n==================== %s（beta=%d） ====================' % (U, BETA))
    say('指示分支门控（训练后）: 均值 %.3f，范围 %.3f..%.3f' % (np.mean(gates), min(gates), max(gates)))
    # ---- 核对：V0 / MASTER 的 RankIC 与记录、逐日与预测库 ----
    for col, rd, tag in (('v0', 'results_X' + sfx, 'base_ind_si'), ('base', 'results_' + U, 'base')):
        r611 = np.array([float(pd.read_csv(os.path.join('w611', 'backup_server', rd, '%s_%d.csv' % (tag, s))).RankIC.iloc[-1]) for s in range(16)])
        r619 = np.array([float(pd.read_csv(os.path.join('backup_server', rd, '%s_%d.csv' % (tag, s))).RankIC.iloc[-1]) for s in range(16)])
        g611 = D611.groupby('seed')[col].mean().values
        g619 = D.groupby('seed')[col].mean().values
        e611, e619 = np.abs(g611 - r611).max(), np.abs(g619 - r619).max()
        pdly = pd.read_csv(os.path.join('preds', '%s_%s_daily.csv' % (U, tag)))
        j = D[['seed', 'date', col]].merge(pdly[['seed', 'date', 'RIC']], on=['seed', 'date'])
        assert len(j) == 16 * 619
        say('核对 %-4s（%s）：611 天 RankIC 与 w611 记录最大差 %.1e（容差 2e-6）；619 天与原记录最大差 %.1e；'
            '逐日与 preds/%s_%s_daily.csv 最大差 %.1e' % (col, tag, e611, e619, U, tag, (j[col] - j.RIC).abs().max()))
        assert e611 < 2e-6, '%s %s 611 天 RankIC 与记录不符（%.2e）' % (U, col, e611)
        assert e619 < 2e-4, '%s %s 619 天 RankIC 与原记录不符（%.2e）' % (U, col, e619)

    # ---- 官方 predict() 路径逐日核对（p06x_verify 的推理部分），611 天窗口 ----
    os.environ['MASTER_TEST_START'] = T0
    for s in (() if REUSED else CHECK_SEEDS):
        mm = ind_m[s]
        pr, met = mm.predict(dl)
        Lc = mm._init_data_loader(dl, shuffle=False, drop_last=False)
        labs = np.concatenate([torch.squeeze(d_, dim=0)[:, -1, -1].numpy() for d_ in Lc])
        dt = np.asarray(pr.index.get_level_values('datetime'))
        cut = np.flatnonzero(np.r_[True, dt[1:] != dt[:-1], True])
        off = {str(dt[a])[:10]: calc_ic(pr.values[a:b], labs[a:b])[1] for a, b in zip(cut[:-1], cut[1:])}
        mine = D[D.seed == s].set_index('date').v0
        dif = max(abs(off[d_] - mine[d_]) for d_ in mine.index)
        say('官方 predict() 核对 种子 %d：MASTER_TEST_START=%s 返回 RankIC %.6f，本脚本 V0 611 天均值 %.6f（差 %.1e）；'
            '619 天逐日最大差 %.1e' % (s, T0, met['RIC'], D611[D611.seed == s].v0.mean(),
                                    abs(met['RIC'] - D611[D611.seed == s].v0.mean()), dif))
        assert abs(met['RIC'] - D611[D611.seed == s].v0.mean()) < 2e-6
    del os.environ['MASTER_TEST_START']
    del ind_m, base_m
    torch.cuda.empty_cache()

    for nm, DD, nd in (('611 天（2020-07-01..2022-12-30，正式口径）', D611, 611), ('619 天（旧口径，仅作对照）', D, 619)):
        DD = DD.copy()
        say('\n--- %s：%d 天（切换前 %d 天，切换后 %d 天） ---' % (nm, nd, DD[DD.post == 0].date.nunique(), DD[DD.post == 1].date.nunique()))
        # 未训练标签占测试股票日的比例
        d0 = DD[DD.seed == 0]
        say('未训练标签（74–77）占测试股票日：全期 %.2f%%，切换前 %.2f%%，切换后 %.2f%%；切换后每天 %.1f 只；V4 冻结后切换后每天改标 %.1f 只' % (
            100 * d0.n_unseen.sum() / d0.n.sum(), 100 * d0[d0.post == 0].n_unseen.sum() / d0[d0.post == 0].n.sum(),
            100 * d0[d0.post == 1].n_unseen.sum() / d0[d0.post == 1].n.sum(),
            d0[d0.post == 1].n_unseen.mean(), d0[d0.post == 1].n_relab.mean()))
        say('指示分支 − MASTER（按种子配对，n=16；均值、SD、>0 的种子数、t 检验 p）')
        for col, bcol, lab_ in (('v0', 'base', 'V0 原样（记录口径）'), ('v1', 'base', 'V1 未训练行置零'),
                                ('v4', 'base', 'V4 切换后冻结为 2021-07-29 代码'), ('v0_sub', 'base_sub', 'SUB 只在已训练标签的股票上')):
            parts = []
            for per, g in (('全期', DD), ('切换前', DD[DD.post == 0]), ('切换后', DD[DD.post == 1])):
                d = g.groupby('seed')[col].mean().values - g.groupby('seed')[bcol].mean().values
                parts.append('%s %+.5f (SD %.5f, >0 %2d/16, p=%.2g)' % (per, d.mean(), d.std(ddof=1), (d > 0).sum(),
                                                                       stats.ttest_1samp(d, 0).pvalue))
            say('  %-30s ' % lab_ + ' | '.join(parts))
        # 季度拆分
        DD['q'] = pd.to_datetime(DD.date).dt.to_period('Q').astype(str)
        say('季度拆分（指示分支 − MASTER，按种子均值；括号内为 >0 的种子数、t 检验 p）：')
        say('  %-7s %4s %8s  %-28s %-28s %-28s %-28s' % ('季度', '天数', '未训练/天', 'V0', 'V1', 'V4', 'SUB'))
        for q, g in DD.groupby('q'):
            cells = []
            for col, bcol in (('v0', 'base'), ('v1', 'base'), ('v4', 'base'), ('v0_sub', 'base_sub')):
                d = g.groupby('seed')[col].mean().values - g.groupby('seed')[bcol].mean().values
                cells.append('%+.5f (%2d/16, p=%.2g)' % (d.mean(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue))
            say('  %-7s %4d %8.1f  %-28s %-28s %-28s %-28s' % (q, g.date.nunique(), g[g.seed == 0].n_unseen.mean(), *cells))
        # 按年拆分（V0）
        DD['yr'] = DD.date.str[:4]
        for y, g in DD.groupby('yr'):
            d = g.groupby('seed').v0.mean().values - g.groupby('seed').base.mean().values
            say('  年份 %s：%3d 天，V0 − MASTER %+.5f，>0 %2d/16，p=%.2g' % (y, g.date.nunique(), d.mean(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue))
        # 逐日层面：种子平均逐日差的 HAC、逐日差跨种子相关、季度层面 t
        DD['d_v0'] = DD.v0 - DD.base
        dd = DD.groupby('date').d_v0.mean()
        pre, post = dd[dd.index < SWITCH].values, dd[dd.index >= SWITCH].values
        say('  V0 种子平均逐日差：全期 %+.5f（HAC lag5 p=%.2g，lag20 p=%.2g）；切换前 %+.5f（lag5 p=%.2g）；切换后 %+.5f（lag5 p=%.2g）' % (
            dd.mean(), hac_p(dd.values, 5), hac_p(dd.values, 20), pre.mean(), hac_p(pre, 5), post.mean(), hac_p(post, 5)))
        ps = [hac_p(DD[DD.seed == s].d_v0.values, 5) for s in range(16)]
        piv = DD.pivot(index='date', columns='seed', values='d_v0')
        c = piv.corr().values
        say('  V0 单种子逐日 HAC（lag5）p<0.05 的种子 %d/16；逐日差跨种子两两相关均值 %.3f' % (
            sum(p < 0.05 for p in ps), c[~np.eye(16, dtype=bool)].mean()))
        qm = DD[DD.q != '2020Q2'].groupby('q').d_v0.mean()
        say('  V0 季度层面（%d 个完整季度，种子平均）：均值 %+.5f，SD %.5f，t p=%.2g，为负 %d/%d' % (
            len(qm), qm.mean(), qm.std(ddof=1), stats.ttest_1samp(qm, 0).pvalue, (qm < 0).sum(), len(qm)))
    say('（%s 推理与汇总用时 %.0f 秒）' % (U, time.time() - t_start))

# ---- embedding 行训练前后位移（p06d_emb_drift 的逻辑；CPU 按 shared_init 重建初值，与窗口无关） ----
say('\n==================== embedding 行位移（与窗口无关） ====================')
inv = {v: k for k, v in ig.vocab.items()}
inv[NI] = 'unk'
for U, beta in (('csi300', 5), ('csi800', 2)):
    disp = []
    for s in range(16):
        m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=beta,
                        gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=None, seed=s,
                        train_stop_loss_thred=0.95, save_path='.', save_prefix='x', use_graph=False, shared_init=True,
                        industry_embed=True, industry_graph=ig)
        w0 = m.model.ind_embed.emb.weight.detach().cpu().numpy().copy()
        sd = torch.load(os.path.join(W, '%s_opensource_base_ind_si_%d.pkl' % (U, s)), map_location='cpu')
        w1 = sd['ind_embed.emb.weight'].numpy()
        disp.append(np.linalg.norm(w1 - w0, axis=1) / np.linalg.norm(w0, axis=1))
        del m
    disp = np.array(disp)
    trained = [i for i in range(disp.shape[1]) if i not in UNSEEN_IDX]
    say('%s：相对位移 ||W_训练后 − W_初值|| / ||W_初值||；未训练行 %s 最大 %.2e（各行最大 %s）；其余已训练行 16 种子均值范围 %.2f–%.2f' % (
        U, '/'.join(UNSEEN), disp[:, UNSEEN_IDX].max(), ', '.join('%s:%.1e' % (l, disp[:, ig.vocab[l]].max()) for l in UNSEEN),
        disp[:, trained].mean(0).min(), disp[:, trained].mean(0).max()))
out.close()
