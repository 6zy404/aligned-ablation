"""集成效果（修正版）。ens_new.py 的 k=1 是 12 次随机抽 1 个种子的平均（0.06906），
不等于 16 个种子的真实单模型均值（0.06860），导致集成提升被低估。本脚本：
k=1 用全部 16 个；k=2 穷举 120 对；k=3/5/8/12 各随机 200 组（种子 0）；k=16 全部。
先核对 k=1 均值与结果文件记录一致，再报集成提升。
2026-10-10（第三份审阅，主口径改为 611 天）：若当前目录的 ens_compare_preds.npz 带 dates 键（w611/ 镜像），
不推理、不读测试集 pkl，改读统一预测库 preds/csi300_base.npz（脚本所在目录下），从 cut[8] 起取 611 天
（断言 dates[8] == '2020-07-01'、共 611 天），k=1 与 w611 结果文件逐个核对（容差 2e-6，超出即停止）。
其余口径与随机数种子不变。在 MASTER/ 下运行时行为不变。用法：cd w611 && python ../ens_fix.py"""
import os, pickle, itertools, numpy as np, pandas as pd, torch
from master import MASTERModel
from base_model import calc_ic

SEEDS = list(range(16))
try:   # 2026-10-10：带 dates 键的 ens_compare_preds.npz 只存在于 w611/ 镜像 → 611 天模式
    with np.load('ens_compare_preds.npz') as _z: W611 = 'dates' in _z.files
except FileNotFoundError:
    W611 = False
if W611:
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preds', 'csi300_base.npz'))
    cut, dts = z['cut'], z['dates']
    assert len(dts) == 619 and len(cut) == 620 and dts[8] == '2020-07-01' and dts[7] < '2020-07-01', (len(dts), dts[7:9])
    assert list(z['seeds']) == SEEDS, z['seeds']
    with np.load('ens_compare_preds.npz') as _z: assert np.array_equal(_z['dates'], dts[8:]), '预测库日期与 w611 镜像不一致'
    zp, zl = z['preds'], z['labels']   # npz 每次取键都会重新解压，先取出一次
    days = [(None, zl[cut[i]:cut[i + 1]]) for i in range(8, len(dts))]
    assert len(days) == 611
    P = [[zp[s][cut[i]:cut[i + 1]] for i in range(8, len(dts))] for s in range(len(SEEDS))]
    print('611 天模式：预测库 preds/csi300_base.npz，%d 天（%s..%s），不推理' % (len(days), dts[8], dts[-1]), flush=True)
else:
    dl = pickle.load(open('data/opensource/csi300_dl_test.pkl', 'rb'))
    m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
                    gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                    train_stop_loss_thred=0.95, save_path='model', save_prefix='x', use_graph=False)
    days = [(torch.squeeze(d, 0)[:, :, 0:-1].float(), torch.squeeze(d, 0)[:, -1, -1].numpy())
            for d in m._init_data_loader(dl, shuffle=False, drop_last=False)]
labels = [lb for _, lb in days]
if not W611:
    P = []
    for s in SEEDS:
        m.load_param('backup_server/model/csi300_opensource_base_%d.pkl' % s); m.model.eval()
        with torch.no_grad():
            P.append([m.model(f.to(m.device), None).cpu().numpy().ravel() for f, _ in days])
R = [[pd.Series(p).rank(pct=True).values for p in ps] for ps in P]      # 按日秩归一化

def ric(pred_days):
    return np.mean([calc_ic(p, l)[1] for p, l in zip(pred_days, labels)])

def ens(src, idx):
    return [np.mean([src[i][d] for i in idx], axis=0) for d in range(len(days))]

single = np.array([ric(P[s]) for s in SEEDS])
rec = np.array([pd.read_csv('backup_server/results_csi300/base_%d.csv' % s).RankIC.iloc[0] for s in SEEDS])
print('k=1 核对：16 个单模型均值 %.5f | 记录均值 %.5f | 逐个最大差 %.1e' % (single.mean(), rec.mean(), abs(single - rec).max()), flush=True)
if W611: assert abs(single - rec).max() < 2e-6, ('611 天单模型 RankIC 与 w611 记录不符', abs(single - rec).max())   # 2026-10-10
rng = np.random.default_rng(0)
print('%-4s %-6s %-22s %-22s' % ('k', '组数', '原始平均 RankIC', '秩归一化 RankIC'), flush=True)
for k in (1, 2, 3, 5, 8, 12, 16):
    subs = ([[s] for s in SEEDS] if k == 1 else [list(c) for c in itertools.combinations(SEEDS, 2)] if k == 2
            else [SEEDS] if k == 16 else [list(rng.choice(SEEDS, k, replace=False)) for _ in range(200)])
    raw = np.array([ric(ens(P, s)) for s in subs]); rk = np.array([ric(ens(R, s)) for s in subs])
    print('%-4d %-6d %.5f ± %.5f      %.5f ± %.5f' % (k, len(subs), raw.mean(), raw.std(ddof=1) if len(raw) > 1 else 0,
          rk.mean(), rk.std(ddof=1) if len(rk) > 1 else 0), flush=True)
    if k == 16:
        print('集成提升（k=16 − 16 个单模型均值）：原始 %+.5f（%+.1f%%）｜秩归一化 %+.5f（%+.1f%%）' % (
              raw.mean() - single.mean(), (raw.mean() / single.mean() - 1) * 100, rk.mean() - single.mean(), (rk.mean() / single.mean() - 1) * 100), flush=True)
