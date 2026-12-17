"""
量 16 个基线模型之间的"函数差异"—— Fort 等人那套分析的核心测量。

若不同种子只是同一个解的微小抖动,它们的预测应高度一致;
若落在不同的解上,预测会明显不同,而这正是集成有效的来源。
用已存权重,不重新训练。

2026-10-10(第三份审阅,主口径改为 611 天):若当前目录的 ens_compare_preds.npz 带 dates 键(w611/ 镜像),
不推理、不读测试集 pkl,改读统一预测库 preds/csi300_base.npz(脚本所在目录下),从 cut[8] 起取 611 天
(断言 dates[8] == '2020-07-01'、共 611 天)。其余计算不变。在 MASTER/ 下运行时行为不变。
台账 #11 的旁注「旧权重 0.733」来自旧协议权重 model/csi300_opensource_base_*.pkl(diversity.py),
这批权重不在预测库里,611 天无法不经推理重算,保留为 619 天历史值。
用法:cd w611 && python ../div_new.py
"""
import os, pickle, numpy as np, pandas as pd, torch, itertools
from master import MASTERModel
from base_model import calc_ic

try:   # 2026-10-10:带 dates 键的 ens_compare_preds.npz 只存在于 w611/ 镜像 → 611 天模式
    with np.load('ens_compare_preds.npz') as _z: W611 = 'dates' in _z.files
except FileNotFoundError:
    W611 = False
if W611:
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'preds', 'csi300_base.npz'))
    cut, dts = z['cut'], z['dates']
    assert len(dts) == 619 and len(cut) == 620 and dts[8] == '2020-07-01' and dts[7] < '2020-07-01', (len(dts), dts[7:9])
    assert list(z['seeds']) == list(range(16)), z['seeds']
    with np.load('ens_compare_preds.npz') as _z: assert np.array_equal(_z['dates'], dts[8:]), '预测库日期与 w611 镜像不一致'
    zp, zl = z['preds'], z['labels']   # npz 每次取键都会重新解压，先取出一次
    days = [(None, zl[cut[i]:cut[i + 1]]) for i in range(8, len(dts))]
    assert len(days) == 611
    print('611 天模式:预测库 preds/csi300_base.npz,%s..%s' % (dts[8], dts[-1]), flush=True)
else:
    with open('data/opensource/csi300_dl_test.pkl', 'rb') as f:
        dl_test = pickle.load(f)
    m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2,
        T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
        gate_input_start_index=158, gate_input_end_index=221,
        n_epochs=1, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=0.95,
        save_path='model', save_prefix='x', use_graph=False)
    loader = m._init_data_loader(dl_test, shuffle=False, drop_last=False)
    days = [(torch.squeeze(d, 0)[:, :, 0:-1].float(), torch.squeeze(d, 0)[:, -1, -1].numpy())
            for d in loader]
print('测试集 %d 个交易日' % len(days), flush=True)

P = []
for s in range(16):
    if W611:   # 2026-10-10
        P.append([zp[s][cut[i]:cut[i + 1]] for i in range(8, len(dts))]); continue
    m.load_param('backup_server/model/csi300_opensource_base_%d.pkl' % s); m.model.eval()
    with torch.no_grad():
        P.append([m.model(f.to(m.device), None).cpu().numpy().ravel() for f, _ in days])
    print('  seed %-2d 完成' % s, flush=True)

# 逐日算两两模型间预测的秩相关,再对日取平均
pairs = list(itertools.combinations(range(16), 2))
sp = []
for i, j in pairs:
    v = [pd.Series(P[i][d]).corr(pd.Series(P[j][d]), method='spearman') for d in range(len(days))]
    sp.append(np.nanmean(v))
sp = np.array(sp)

# 作为参照:模型自身预测与真实标签的秩相关(即 RankIC)
labels = [l for _, l in days]
own = [np.nanmean([calc_ic(P[i][d], labels[d])[1] for d in range(len(days))]) for i in range(16)]
if W611:   # 2026-10-10:611 天单模型 RankIC 与 w611 结果文件逐个核对
    _d = max(abs(own[i] - float(pd.read_csv('backup_server/results_csi300/base_%d.csv' % i).RankIC.iloc[0])) for i in range(16))
    print('611 天单模型 RankIC 与 w611 记录最大差 %.1e' % _d, flush=True); assert _d < 2e-6, _d

print()
print('=== 16 个模型两两之间的预测秩相关(%d 对) ===' % len(pairs))
print('  均值 %.4f   范围 %.4f – %.4f' % (sp.mean(), sp.min(), sp.max()))
print()
print('=== 参照 ===')
print('  单模型与真实标签的秩相关(RankIC): %.4f' % np.mean(own))
print()
print('解读:模型彼此之间的相关(%.3f)远高于它们与标签的相关(%.3f),' % (sp.mean(), np.mean(own)))
print('说明它们大体在做同一件事;而 1 - %.3f = %.3f 的不一致,' % (sp.mean(), 1 - sp.mean()))
print('就是集成能利用的多样性。')
