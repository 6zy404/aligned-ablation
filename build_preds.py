"""统一预测库（2026-10-10，第三份审阅意见 05：测试窗口改为发布方定义的 611 天）。
发布方测试段为 2020-07-01..2022-12-30（611 天）。qlib 0.9.7 的 TSDataSampler.get_index 不看 start_idx，
predict() 因此连同 06-17..06-30 这 8 个回看补齐日一起打分（619 天）。模型逐日独立打分，去掉这 8 天
与只对 611 天打分完全等价，所以这里照旧在 619 天上重算，下游再按日期筛。
做法：用保存的权重在本机逐日重算预测（循环与 SequenceModel.predict 相同），逐种子核对 619 天 RankIC
与结果文件记录值（容差 2e-4），写 preds/{U}_{tag}.npz（float32 预测、标签、日切点、日期、股票）
和 preds/{U}_{tag}_daily.csv（逐种子逐日 IC / RankIC）。
用法: python build_preds.py csi300 [tag,tag,...]"""
import csv, os, pickle, re, sys, time
import numpy as np, pandas as pd, torch
from base_model import calc_ic
from master import MASTERModel
from baselines import BaselineModel

U = sys.argv[1]
BS = 'backup_server'
sfx = U[3:]
MASTER_TAGS = {
    'base': 'results_' + U,
    'graph_gat': 'results_B' if U == 'csi300' else 'results_B800',
    'graph_gat_rand': 'results_B' if U == 'csi300' else 'results_B800',
    'graph_gat_rand1': 'results_S' + sfx, 'graph_gat_rand2': 'results_S' + sfx,
    'graph_gat_si': 'results_SI' + sfx, 'graph_gat_rand_si': 'results_SI' + sfx,
    'base_ind_si': 'results_X' + sfx, 'graph_gat_fixed_si': 'results_X' + sfx,
    'base_dm': 'results_D' + sfx,
    'base_ffn': 'results_E' + sfx, 'base_ffn_si': 'results_E' + sfx,
}
GRU_RUNS = {}       # tag -> [(seed, results csv, weight path)]；基线编码器也放这里（与 MASTER 同一来源：本机推理）
for t in ('gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221'):
    GRU_RUNS[t] = [(s, '%s/results_%s/%s_%d.csv' % (BS, U, t, s), '%s/model/%s_%s_%d.pkl' % (BS, U, t, s)) for s in range(16)]
if U == 'csi300':
    GRU_RUNS['gru158_Fo0'] = [(s, '%s/results_F/gru158_Fo0_%d.csv' % (BS, s), '%s/model/csi300_gru158_Fo0_%d.pkl' % (BS, s))
                              for s in range(8)]
    for k in range(1, 8):
        GRU_RUNS['gru158_Fo%d' % k] = [(0, '%s/results_F/gru158_Fo%d_0.csv' % (BS, k),
                                        '%s/model/csi300_gru158_Fo%d_0.pkl' % (BS, k))]
    sc = [0] + [int(x) for x in open('seedchk_seeds.txt').read().split()]
    GRU_RUNS['gru158_seedchk'] = [(s, 'results_seedchk/gru158_seedchk_%d.csv' % s, 'model/csi300_gru158_seedchk_%d.pkl' % s)
                                  for s in sc if os.path.exists('results_seedchk/gru158_seedchk_%d.csv' % s)]
LOCAL = {'local_base': [(0, None, 'preSI/t25_0.pkl'), (1, None, 'preSI/hw_1.pkl')]} if U == 'csi300' else {}

want = sys.argv[2].split(',') if len(sys.argv) > 2 else list(MASTER_TAGS) + list(GRU_RUNS) + list(LOCAL)
dl = pickle.load(open('data/opensource/%s_dl_test.pkl' % U, 'rb'))
CFG = dict(n_epochs=1, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=-1.0, save_path='.', save_prefix='x')
MKW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
           beta=5 if U == 'csi300' else 2, gate_input_start_index=158, gate_input_end_index=221, **CFG)
_graphs = {}


def graph(level, shuffle_seed, mode):
    from industry_graph import IndustryGraph
    k = (level, shuffle_seed, mode)
    if k not in _graphs:
        _graphs[k] = IndustryGraph('industry_raw.csv', level=level, shuffle_seed=shuffle_seed, shuffle_mode=mode)
    return _graphs[k]


def nn(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) or v == '' else v


def build_master(tag, row):
    use_graph = tag.startswith('graph')
    emb, dm = '_ind' in tag, '_dm' in tag
    ig, gkw = None, {}
    if use_graph or emb or dm:
        ss = nn(row.get('shuffle_seed')) if use_graph else None
        ig = graph(int(float(nn(row.get('graph_level')) or 1)), None if ss is None else int(float(ss)),
                   'fixed' if 'fixed' in tag else 'daily')
        if use_graph:
            gkw = dict(row_normalize=str(row.get('row_normalize')) == 'True', self_loop=str(row.get('self_loop')) == 'True')
    return MASTERModel(use_graph=use_graph, graph_mode=nn(row.get('graph_mode')) or 'scalar',
                       lam_trainable=str(row.get('lam_trainable')) != 'False',
                       shared_init='_si' in tag, extra_ffn='ffn' in tag, industry_embed=emb, industry_demean=dm,
                       industry_graph=ig, graph_kwargs=gkw, **MKW)


def run(m):
    """与 SequenceModel.predict 相同的逐日循环，另外记下逐日 IC / RankIC 和日期、股票。"""
    m.model.eval()
    L = m._init_data_loader(dl, shuffle=False, drop_last=False)
    sp = L.sampler
    P, Y, day = [], [], []
    for k, data in enumerate(L):
        data = torch.squeeze(data, dim=0)
        feature = data[:, :, 0:-1].to(m.device)
        label = data[:, -1, -1]
        adj = m._adj_for_batch(sp, k, feature.shape[0])
        ind = m._ind_for_batch(sp, k, feature.shape[0])
        feature = m._demean_features(feature, ind)
        with torch.no_grad():
            pred = m._call_model(feature.float(), adj, ind).detach().cpu().numpy()
        lab = label.detach().numpy()
        ic, ric = calc_ic(pred, lab)
        P.append(pred.ravel()); Y.append(lab.ravel()); day.append((k, str(sp.day_dates[k])[:10], ic, ric))
    return np.concatenate(P), np.concatenate(Y), day, sp


os.makedirs('preds', exist_ok=True)
for tag in want:
    t0 = time.time()
    if tag in MASTER_TAGS:
        runs = []
        for s in range(16):
            row = next(csv.DictReader(open('%s/%s/%s_%d.csv' % (BS, MASTER_TAGS[tag], tag, s), encoding='utf-8')))
            runs.append((s, row, '%s/%s' % (BS, row['weight_file'])))
    elif tag in GRU_RUNS:
        runs = [(s, next(csv.DictReader(open(r, encoding='utf-8'))), w) for s, r, w in GRU_RUNS[tag]]
    else:
        runs = [(s, None, w) for s, r, w in LOCAL[tag]]
    P, rows, rec, got, seeds = [], [], [], [], []
    for s, row, w in runs:
        if tag in GRU_RUNS:
            arch, dfeat = re.match(r'(gru|lstm|transformer)(\d+)', tag).groups()
            m = BaselineModel(arch, d_feat=int(dfeat), **CFG)
        elif tag in LOCAL:
            # preSI/t25_0.pkl 是 test_bitwise_25.py 最后存下的「纯容量分支_si、门控固定 0」模型，
            # 门控为 0 时其预测与原版 MASTER 逐位相同（台账 #48a），所以按带容量分支的结构加载并断言门控为 0。
            sd = torch.load(w, map_location='cpu')
            ffn = any('.gate' in k for k in sd)
            if ffn:
                g = [float(v.abs().max()) for k, v in sd.items() if k.endswith('.gate')]
                assert g and max(g) == 0.0, (w, g)
            m = MASTERModel(extra_ffn=ffn, **MKW)
        else:
            m = build_master(tag, row or {})
        m.load_param(w)
        p, y, day, sp = run(m)
        r619 = float(np.mean([d[3] for d in day]))
        if row is not None:
            r = float(row['RankIC'])
            assert abs(r619 - r) < 2e-4, '%s %s seed %d 重算 %.6f 与记录 %.6f 不符' % (U, tag, s, r619, r)
            rec.append(r)
        else:
            rec.append(np.nan)
        got.append(r619); seeds.append(s); P.append(p.astype(np.float32))
        rows += [(tag, s, k, d, ic, ric) for k, d, ic, ric in day]
        del m; torch.cuda.empty_cache()
    idx = dl.get_index()
    dt = np.asarray(idx.get_level_values('datetime'))
    inst = np.asarray(idx.get_level_values('instrument')).astype(str)
    cut = np.flatnonzero(np.r_[True, dt[1:] != dt[:-1], True])
    np.savez_compressed('preds/%s_%s.npz' % (U, tag), preds=np.vstack(P), labels=y.astype(np.float32), cut=cut,
                        dates=pd.to_datetime(dt[cut[:-1]]).strftime('%Y-%m-%d').values.astype(str), inst=inst,
                        seeds=np.array(seeds), rec_ric619=np.array(rec), ric619=np.array(got))
    pd.DataFrame(rows, columns=['tag', 'seed', 'day', 'date', 'IC', 'RIC']).to_csv('preds/%s_%s_daily.csv' % (U, tag), index=False)
    dif = np.nanmax(np.abs(np.array(got) - np.array(rec))) if row is not None else float('nan')
    print('%s %-20s %2d 个模型  619 天 RankIC 与记录最大差 %.1e  %.0f 秒' % (U, tag, len(runs), dif, time.time() - t0), flush=True)
