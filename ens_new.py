"""
集成效果测量:不训练,只用已有的 16 个基线权重。

16 次基线训练的 RankIC 在种子间标准差 0.0033(相对波动 5%),
比我们试过的任何改动都大一个量级。如果把多个种子的预测平均能吃掉这部分方差,
那"降方差"就是比"加信息"更值得做的方向 —— 而这一点用现成权重就能验证。

不同模型输出尺度不同,直接平均会被尺度大的主导,所以同时报按日秩归一化的版本。
"""
import pickle, numpy as np, pandas as pd, torch, itertools
from master import MASTERModel
from base_model import calc_ic

SEEDS = list(range(16))
with open('data/opensource/csi300_dl_test.pkl', 'rb') as f:
    dl_test = pickle.load(f)

def make():
    return MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
        gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=1, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=0.95,
        save_path='model', save_prefix='x', use_graph=False)

m = make()
loader = m._init_data_loader(dl_test, shuffle=False, drop_last=False)
days = []
for data in loader:
    d = torch.squeeze(data, dim=0)
    days.append((d[:, :, 0:-1].float(), d[:, -1, -1].numpy()))
print('测试集 %d 个交易日' % len(days), flush=True)

all_preds = []
for s in SEEDS:
    m.load_param('backup_server/model/csi300_opensource_base_%d.pkl' % s)
    m.model.eval()
    ps = []
    with torch.no_grad():
        for feat, _ in days:
            ps.append(m.model(feat.to(m.device), None).detach().cpu().numpy().ravel())
    all_preds.append(ps)
    print('  seed %-2d 预测完成' % s, flush=True)

labels = [lb for _, lb in days]

def metrics(pred_days):
    ic = [calc_ic(p, l) for p, l in zip(pred_days, labels)]
    a = np.array(ic)
    return np.nanmean(a[:, 0]), np.nanmean(a[:, 1])

def combine(idx, rank_norm):
    out = []
    for di in range(len(days)):
        cols = []
        for i in idx:
            v = all_preds[i][di]
            if rank_norm:
                v = pd.Series(v).rank(pct=True).values
            cols.append(v)
        out.append(np.mean(cols, axis=0))
    return out

rng = np.random.default_rng(0)
print('\n%-6s %-22s %-22s' % ('k', '原始平均 IC/RankIC', '秩归一化 IC/RankIC'))
for k in [1, 2, 3, 5, 8, 12, 16]:
    subs = [SEEDS] if k == 16 else [list(rng.choice(SEEDS, k, replace=False)) for _ in range(12)]
    r = {}
    for rn in (False, True):
        vals = [metrics(combine(s, rn)) for s in subs]
        r[rn] = np.mean(vals, axis=0)
    print('%-6d %-22s %-22s' % (k, '%.5f / %.5f' % tuple(r[False]), '%.5f / %.5f' % tuple(r[True])))
