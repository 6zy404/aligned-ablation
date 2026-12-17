"""测试时换图：固定分组模型与逐日置换模型（2026-10-10，第三份审阅意见 06c；移植自
内部复核记录 与 p06c_x2_rand_swap.py，窗口改为 611 天）。
目的：不重训，只用保存的权重推理，检验
  (1) 16 个固定分组模型（graph_gat_fixed_si，训练用键 42 的固定分组）在测试时换成
      (a) 逐日置换图（daily，种子 42），(b) 键 1、键 2 的固定分组 后 RankIC 的变化；
  (2) 反向：16 个逐日置换模型（graph_gat_rand_si，训练用逐日置换 42）换成键 42（及键 1）的固定分组后的变化。
  先核对每个模型用自己训练时的图重算的 RankIC 与 w611 结果文件（611 天）记录一致（容差 2e-6），否则停止。
做法：测试集按天只读一遍，每天把 32 个模型在需要的各张图上各前向一次（前向与 SequenceModel.predict 相同：
  model(feature.float(), adj)，adj 来自 IndustryGraph.adj_for，row_normalize=False、self_loop=False），逐日算 IC / RankIC。
输入：backup_server/model/{U}_opensource_graph_gat_fixed_si_{s}.pkl、{U}_opensource_graph_gat_rand_si_{s}.pkl（s=0..15）；
  data/opensource/{U}_dl_test.pkl；industry_raw.csv；核对用 w611/backup_server/results_X{300,800}/、results_SI{300,800}/
  （611 天记录）、backup_server/ 下同名目录（619 天记录）、preds/{U}_{tag}_daily.csv（逐日 RankIC）。
窗口：默认 611 天（2020-07-01..2022-12-30）；619 天（含 06-17..06-30 回看补齐日）的结果单列一块，仅作与旧数字对照。
输出：r3_out/swap_fixed_output.txt（每次运行重写），r3_out/swap_fixed_{U}.csv（逐种子、逐图的 611 / 619 天 RankIC），
  r3_out/swap_fixed_{U}_daily.csv（逐模型、逐图、逐日 RankIC）。
用法：在 MASTER/ 下 python r3_swap_fixed.py [csi300] [csi800]（默认两池；需 GPU）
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
T0 = '2020-07-01'
OUTD = os.environ.get('R3_OUTD') or os.path.join(ROOT, 'r3_out')     # R3_OUTD 只在自测时用来改写输出目录
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'swap_fixed_output.txt'), 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.write(s + '\n')
    out.flush()


GKW = dict(row_normalize=False, self_loop=False)
GRAPHS = [('fixed42', 42, 'fixed'), ('fixed1', 1, 'fixed'), ('fixed2', 2, 'fixed'), ('daily42', 42, 'daily')]
# 组名 -> (权重/记录标签, 自身训练图, 测试时使用的图)
ARMS = {'fixed_si': ('graph_gat_fixed_si', 'fixed42', ['fixed42', 'fixed1', 'fixed2', 'daily42']),
        'rand_si': ('graph_gat_rand_si', 'daily42', ['daily42', 'fixed42', 'fixed1'])}


def stat_line(d, nm):
    d = np.asarray(d, dtype=float)
    return '%-34s 均值 %+.5f  SD %.5f  下降 %2d/16  上升 %2d/16  t p=%.2g  Wilcoxon p=%.2g' % (
        nm, d.mean(), d.std(ddof=1), (d < 0).sum(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue,
        stats.wilcoxon(d).pvalue)


def infer(U, BETA, t_start):
    """测试集按天读一遍，返回逐模型、逐图、逐日的 IC / RankIC。"""
    dl = pickle.load(open(os.path.join('data', 'opensource', '%s_dl_test.pkl' % U), 'rb'))
    IG = {nm: IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=s, shuffle_mode=m) for nm, s, m in GRAPHS}

    def build(w):
        m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=BETA,
                        gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                        train_stop_loss_thred=0.95, save_path='model', save_prefix='x', industry_graph=IG['fixed42'],
                        graph_kwargs=GKW, use_graph=True, graph_mode='gat', gate_init=0.1)
        m.load_param(w)
        m.model.eval()
        return m

    MODELS = {arm: [build(os.path.join('backup_server', 'model', '%s_opensource_%s_%d.pkl' % (U, tag, s))) for s in range(16)]
              for arm, (tag, _, _) in ARMS.items()}
    dev = MODELS['fixed_si'][0].device
    L = MODELS['fixed_si'][0]._init_data_loader(dl, shuffle=False, drop_last=False)
    sp = L.sampler
    rows = []
    for k, data in enumerate(L):
        data = torch.squeeze(data, dim=0)
        feature = data[:, :, 0:-1].to(dev)
        lab = data[:, -1, -1].detach().numpy()
        insts, date = sp.day_insts[k], sp.day_dates[k]
        ds = str(date)[:10]
        adj = {nm: IG[nm].adj_for(insts, date, device=dev, **GKW) for nm, _, _ in GRAPHS}
        for g in IG.values():
            g._cache.clear()          # 只读一遍，不需要缓存；CSI800 每张图缓存约 1.6 GB 内存
        with torch.no_grad():
            for arm, (tag, own, use) in ARMS.items():
                for s, m in enumerate(MODELS[arm]):
                    for g in use:
                        pred = m.model(feature.float(), adj[g]).detach().cpu().numpy()
                        ic, ric = calc_ic(pred, lab)
                        rows.append((arm, s, g, k, ds, ic, ric))
        if k % 100 == 0:
            print('  %s day %d/%d %s  %.0fs' % (U, k, len(sp.day_dates), ds, time.time() - t_start), flush=True)
    D = pd.DataFrame(rows, columns=['arm', 'seed', 'graph', 'day', 'date', 'IC', 'RIC'])
    del MODELS
    torch.cuda.empty_cache()
    return D


say('r3_swap_fixed.py 运行于 %s；窗口 611 天（>= %s），619 天单列' % (time.strftime('%Y-%m-%d %H:%M:%S'), T0))
for U in UNIS:
    t_start = time.time()
    BETA = {'csi300': 5, 'csi800': 2}[U]
    sfx = U[3:]
    RD = {'fixed_si': 'results_X' + sfx, 'rand_si': 'results_SI' + sfx}
    DAILY = os.path.join(OUTD, 'swap_fixed_%s_daily.csv' % U)
    if os.environ.get('R3_REUSE_DAILY') == '1' and os.path.exists(DAILY):
        # 只重做汇总（例如改了打印格式）时用：读回上次推理写下的逐日结果，不重新推理
        D = pd.read_csv(DAILY)
        say('（%s：R3_REUSE_DAILY=1，复用已有逐日结果 %s，未重新推理）' % (U, DAILY))
    else:
        D = infer(U, BETA, t_start)
        D.to_csv(DAILY, index=False)

    dates = sorted(D.date.unique())
    assert len(dates) == 619 and dates[8] == T0, (len(dates), dates[:9])
    W = D[D.date >= T0]
    assert W.date.nunique() == 611 and W.date.min() == T0
    M611 = W.groupby(['arm', 'graph', 'seed']).RIC.mean()
    M619 = D.groupby(['arm', 'graph', 'seed']).RIC.mean()

    say('\n==================== %s（beta=%d） ====================' % (U, BETA))
    # ---- 核对：自身训练图的 RankIC 与记录、逐日与预测库 ----
    tab = []
    for arm, (tag, own, use) in ARMS.items():
        r611 = np.array([float(pd.read_csv(os.path.join('w611', 'backup_server', RD[arm], '%s_%d.csv' % (tag, s))).RankIC.iloc[-1]) for s in range(16)])
        r619 = np.array([float(pd.read_csv(os.path.join('backup_server', RD[arm], '%s_%d.csv' % (tag, s))).RankIC.iloc[-1]) for s in range(16)])
        g611 = M611.loc[(arm, own)].values
        g619 = M619.loc[(arm, own)].values
        e611 = np.abs(g611 - r611).max()
        e619 = np.abs(g619 - r619).max()
        pdly = pd.read_csv(os.path.join('preds', '%s_%s_daily.csv' % (U, tag)))
        mine = D[(D.arm == arm) & (D.graph == own)][['seed', 'date', 'RIC']]
        j = mine.merge(pdly[['seed', 'date', 'RIC']], on=['seed', 'date'], suffixes=('', '_p'))
        assert len(j) == 16 * 619
        say('核对 %-9s 自身图 %-7s：611 天 RankIC 与 w611 记录最大差 %.1e（容差 2e-6）；619 天与原记录最大差 %.1e；'
            '逐日 RankIC 与 preds/%s_%s_daily.csv 最大差 %.1e' % (arm, own, e611, e619, U, tag, (j.RIC - j.RIC_p).abs().max()))
        assert e611 < 2e-6, '%s %s 自身图 611 天 RankIC 与记录不符（%.2e）' % (U, arm, e611)
        assert e619 < 2e-4, '%s %s 自身图 619 天 RankIC 与原记录不符（%.2e）' % (U, arm, e619)
        for s in range(16):
            r = dict(universe=U, arm=arm, seed=s, rec611=r611[s], rec619=r619[s])
            for g in use:
                r['%s_611' % g] = M611.loc[(arm, g, s)]
                r['%s_619' % g] = M619.loc[(arm, g, s)]
            tab.append(r)
    T = pd.DataFrame(tab)
    T.to_csv(os.path.join(OUTD, 'swap_fixed_%s.csv' % U), index=False)

    for lab, M, nd in (('611 天（2020-07-01..2022-12-30，正式口径）', M611, 611), ('619 天（旧口径，仅作对照）', M619, 619)):
        say('\n--- %s：%d 天 ---' % (lab, nd))
        for arm, (tag, own, use) in ARMS.items():
            base = M.loc[(arm, own)].values
            say('%s 模型（%s）：自身图 %s 的 RankIC 均值 %.5f（SD %.5f）' % (arm, tag, own, base.mean(), base.std(ddof=1)))
            for g in use:
                if g == own:
                    continue
                say('  ' + stat_line(M.loc[(arm, g)].values - base, '%s − 自身 %s' % (g, own)))
    say('（%s 用时 %.0f 秒）' % (U, time.time() - t_start))
out.close()
