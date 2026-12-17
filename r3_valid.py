"""验证段上的图效应（2026-10-10，第三份审阅意见 06b 的 MISSED 一条；移植自 内部复核记录 的推理部分）。
目的：用保存的权重在发布方声明的验证段（dl.start = 2020-04-01 .. 2020-06-30，59 天；即 MASTER_TEST_START=declared 的筛法）
  上重算 MASTER（base）与对齐真实图（graph_gat_si）各 16 个种子的 RankIC，报告
  对齐真实图 − MASTER（按种子配对：均值、SD、>0 的种子数、t 检验 p、Wilcoxon p）以及 MASTER / 对齐真实图自身的验证 RankIC。
  模型训练时没有用验证集早停（固定 25 轮），所以这是一段未参与选模的样本外时段；但官方验证集有处理器缺陷
  （README：用了 learn_processor），且与训练集重叠，只作时间稳定性的补充证据。
做法：验证集按天只读一遍，每天 32 个模型各前向一次（与 SequenceModel.predict 相同：model(feature.float(), adj)，
  真实图 adj 来自 IndustryGraph.adj_for，row_normalize=False、self_loop=False），逐日算 RankIC；
  另用官方 predict()（MASTER_TEST_START=declared）对两组的种子 0 核对 59 天均值。
输入：backup_server/model/{U}_opensource_base_{s}.pkl、{U}_opensource_graph_gat_si_{s}.pkl（s=0..15）；
  data/opensource/{U}_dl_valid.pkl；industry_raw.csv。
窗口：默认声明验证段 59 天（>= dl.start = 2020-04-01）；全部 67 天（含 03-20..03-31 回看补齐日，即旧口径）单列一块，仅作对照。
输出：r3_out/valid_output.txt（每次运行重写），r3_out/valid_{U}_daily.csv（逐种子逐日 RankIC）。
用法：在 MASTER/ 下 python r3_valid.py [csi300] [csi800]（默认两池；需 GPU）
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
OUTD = os.environ.get('R3_OUTD') or os.path.join(ROOT, 'r3_out')     # R3_OUTD 只在自测时用来改写输出目录
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'valid_output.txt'), 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.write(s + '\n')
    out.flush()


GKW = dict(row_normalize=False, self_loop=False)
ig_real = IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=None)
say('r3_valid.py 运行于 %s；窗口 = 验证集声明起点 dl.start 及以后（59 天）；全部 67 天单列' % time.strftime('%Y-%m-%d %H:%M:%S'))


def stat(d):
    d = np.asarray(d, dtype=float)
    return '%+.5f（SD %.5f，>0 %2d/16，t p=%.2g，Wilcoxon p=%.2g）' % (
        d.mean(), d.std(ddof=1), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue)


for U in UNIS:
    t_start = time.time()
    BETA = {'csi300': 5, 'csi800': 2}[U]
    dl = pickle.load(open(os.path.join('data', 'opensource', '%s_dl_valid.pkl' % U), 'rb'))
    DSTART = str(dl.start)[:10]
    assert DSTART == '2020-04-01', DSTART

    def build(arm, s):
        kw = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=BETA,
                  gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                  train_stop_loss_thred=0.95, save_path='model', save_prefix='x')
        if arm == 'base':
            m = MASTERModel(industry_graph=None, graph_kwargs=None, use_graph=False, **kw)
            tag = 'base'
        else:
            m = MASTERModel(industry_graph=ig_real, graph_kwargs=GKW, use_graph=True, graph_mode='gat', gate_init=0.1, **kw)
            tag = 'graph_gat_si'
        m.load_param(os.path.join('backup_server', 'model', '%s_opensource_%s_%d.pkl' % (U, tag, s)))
        m.model.eval()
        return m

    MODELS = {arm: [build(arm, s) for s in range(16)] for arm in ('base', 'real_si')}
    dev = MODELS['base'][0].device
    L = MODELS['base'][0]._init_data_loader(dl, shuffle=False, drop_last=False)
    sp = L.sampler
    rows = []
    for k, data in enumerate(L):
        data = torch.squeeze(data, dim=0)
        feature = data[:, :, 0:-1].to(dev)
        lab = data[:, -1, -1].detach().numpy()
        insts, date = sp.day_insts[k], sp.day_dates[k]
        ds = str(date)[:10]
        adj = ig_real.adj_for(insts, date, device=dev, **GKW)
        ig_real._cache.clear()
        with torch.no_grad():
            for arm, ms in MODELS.items():
                for s, m in enumerate(ms):
                    pred = m.model(feature.float(), None if arm == 'base' else adj).detach().cpu().numpy()
                    ic, ric = calc_ic(pred, lab)
                    rows.append((arm, s, k, ds, ic, ric))
    D = pd.DataFrame(rows, columns=['arm', 'seed', 'day', 'date', 'IC', 'RIC'])
    D.to_csv(os.path.join(OUTD, 'valid_%s_daily.csv' % U), index=False)
    dates = sorted(D.date.unique())
    assert len(dates) == 67 and dates[0] == '2020-03-20' and dates[-1] == '2020-06-30', (len(dates), dates[:3], dates[-1])
    DW = D[D.date >= DSTART]
    assert DW.date.nunique() == 59 and DW.date.min() == '2020-04-01', (DW.date.nunique(), DW.date.min())

    say('\n==================== %s（beta=%d）验证集 ====================' % (U, BETA))
    # 官方 predict() 路径核对（MASTER_TEST_START=declared → 只在 dl.start 及以后算指标）
    os.environ['MASTER_TEST_START'] = 'declared'
    for arm in ('base', 'real_si'):
        _, met = MODELS[arm][0].predict(dl)
        mine = DW[(DW.arm == arm) & (DW.seed == 0)].RIC.mean()
        say('核对 %-7s 种子 0：官方 predict()（MASTER_TEST_START=declared）RankIC %.6f，本脚本 59 天均值 %.6f，差 %.1e' % (
            arm, met['RIC'], mine, abs(met['RIC'] - mine)))
        assert abs(met['RIC'] - mine) < 2e-6
    del os.environ['MASTER_TEST_START']
    del MODELS
    torch.cuda.empty_cache()

    for nm, DD in (('声明验证段 %s..2020-06-30（正式口径）' % DSTART, DW), ('全部打分日 2020-03-20..2020-06-30（旧口径，仅作对照）', D)):
        nd = DD.date.nunique()
        G = DD.groupby(['arm', 'seed']).RIC.mean()
        b, r = G.loc['base'].values, G.loc['real_si'].values
        say('\n--- %s：%d 天 ---' % (nm, nd))
        say('MASTER 验证 RankIC：16 种子均值 %.5f（SD %.5f，范围 %.5f..%.5f）' % (b.mean(), b.std(ddof=1), b.min(), b.max()))
        say('对齐真实图 验证 RankIC：16 种子均值 %.5f（SD %.5f）' % (r.mean(), r.std(ddof=1)))
        say('对齐真实图 − MASTER（按种子配对）：' + stat(r - b))
        dd = DD[DD.arm == 'real_si'].groupby('date').RIC.mean() - DD[DD.arm == 'base'].groupby('date').RIC.mean()
        say('  种子平均逐日差：均值 %+.5f，为正 %d/%d 天' % (dd.mean(), (dd > 0).sum(), nd))
    say('（%s 用时 %.0f 秒）' % (U, time.time() - t_start))
out.close()
