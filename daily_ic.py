"""D：逐日 IC / RankIC。每个权重在测试集上逐日计算，写 daily_ic/{universe}_{tag}.csv。
逐日 RankIC 的均值必须等于结果文件里记录的 RankIC（容差 2e-4），顺带再核一次权重。
用法: python daily_ic.py --universe csi300 --tag gru158"""
import argparse, csv, os, pickle
import numpy as np, pandas as pd, torch
_nt = int(os.environ.get('TORCH_NUM_THREADS', '0') or 0)
if _nt:
    torch.set_num_threads(_nt)
from base_model import calc_ic
from baselines import BaselineModel
from master import MASTERModel

ap = argparse.ArgumentParser()
ap.add_argument('--universe', required=True, choices=['csi300', 'csi800'])
ap.add_argument('--tag', required=True)
a = ap.parse_args()
U, T = a.universe, a.tag

dl = pickle.load(open('data/opensource/%s_dl_test.pkl' % U, 'rb'))
CFG = dict(n_epochs=1, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=-1.0, save_path='.', save_prefix='x')
os.makedirs('daily_ic', exist_ok=True)
rows = []
for s in range(16):
    rec = float(next(csv.DictReader(open('results_%s/%s_%d.csv' % (U, T, s), encoding='utf-8')))['RankIC'])
    if T == 'base':
        m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                        beta=5 if U == 'csi300' else 2, gate_input_start_index=158, gate_input_end_index=221,
                        use_graph=False, **CFG)
        w = 'model/%s_opensource_base_%d.pkl' % (U, s)
    else:
        m = BaselineModel(T[:-3], d_feat=int(T[-3:]), **CFG)
        w = 'model/%s_%s_%d.pkl' % (U, T, s)
    m.load_param(w)
    m.model.eval()
    L = m._init_data_loader(dl, shuffle=False, drop_last=False)
    sp = L.sampler
    day = []
    for k, data in enumerate(L):          # 与 SequenceModel.predict 相同的逐日循环
        data = torch.squeeze(data, dim=0)
        with torch.no_grad():
            pred = m.model(data[:, :, 0:-1].to(m.device).float(), None).detach().cpu().numpy()
        ic, ric = calc_ic(pred.ravel(), data[:, -1, -1].numpy())
        day.append((T, s, k, str(sp.day_dates[k])[:10], ic, ric))
    mr = np.mean([r[5] for r in day])
    assert abs(mr - rec) < 2e-4, '%s %s seed %d 逐日均值 %.6f 与记录 %.6f 不符' % (U, T, s, mr, rec)
    rows += day
    print('%s %-15s seed %2d  %d 天  逐日均值 RankIC %.6f（记录 %.6f，差 %.1e）' % (U, T, s, len(day), mr, rec, abs(mr - rec)), flush=True)
pd.DataFrame(rows, columns=['tag', 'seed', 'day', 'date', 'IC', 'RIC']).to_csv('daily_ic/%s_%s.csv' % (U, T), index=False)
print('写出 daily_ic/%s_%s.csv，%d 行' % (U, T, len(rows)), flush=True)
