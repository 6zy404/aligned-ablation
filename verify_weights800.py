"""加载每个权重重新预测,算出的 RankIC 必须等于结果文件里记录的值。
服务器 5090 与本机 5060Ti 浮点可能有微小差异(此前实测 CPU/GPU 差 ≤4e-5),容差取 2e-4。"""
import csv, os, pickle
from baselines import BaselineModel
from master import MASTERModel
B = 'backup_server'
print('备份完整性: 结果 %d 个, 权重 %d 个' % (len(os.listdir(B + '/results_csi800')) // 2,
      len([f for f in os.listdir(B + '/model') if f.startswith('csi800_')])))
dl_test = pickle.load(open('data/opensource/csi800_dl_test.pkl', 'rb'))
CFG = dict(n_epochs=1, lr=1e-5, GPU=0, seed=0, train_stop_loss_thred=0.95, save_path='.', save_prefix='x')
bad = 0
for tag in ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']:
    for seed in (0, 7, 15):
        rec = float(list(csv.DictReader(open('%s/results_csi800/%s_%d.csv' % (B, tag, seed), encoding='utf-8')))[0]['RankIC'])
        if tag == 'base':
            m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5,
                            beta=2, gate_input_start_index=158, gate_input_end_index=221, use_graph=False, **CFG)
            w = '%s/model/csi800_opensource_base_%d.pkl' % (B, seed)
        else:
            arch, d = tag[:-3], int(tag[-3:])
            m = BaselineModel(arch, d_feat=d, **CFG)
            w = '%s/model/csi800_%s_%d.pkl' % (B, tag, seed)
        m.load_param(w)
        _, met = m.predict(dl_test)
        diff = abs(met['RIC'] - rec); ok = diff < 2e-4; bad += (not ok)
        print('%-15s seed %-2d 记录 %.6f  重算 %.6f  差 %.1e  %s' % (tag, seed, rec, met['RIC'], diff, 'OK' if ok else '<<< 对不上'))
print('\n%s' % ('21 个抽样全部对上' if not bad else '有 %d 个对不上' % bad))
