"""硬件差异核查（2026-09-24）：本机 RTX 5060 Ti 上按统一协议训练原版 MASTER，CSI300，seed 1，25 轮，
与服务器（RTX 5090）results_csi300/base_1.csv 的 RankIC 比较。起因：test_bitwise_25.py 的 seed 0 本机得 0.066686，
服务器为 0.064848，差 0.0018。若 seed 1 也差同一量级，说明 MASTER 的结果对 GPU 型号敏感，论文须写明。"""
import pickle, sys, time
from master import MASTERModel
KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, lr=1e-5, GPU=0, train_stop_loss_thred=-1.0,
          save_path='preSI', save_prefix='hw')
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
dl_tr = pickle.load(open('data/opensource/csi300_dl_train.pkl', 'rb'))
dl_te = pickle.load(open('data/opensource/csi300_dl_test.pkl', 'rb'))
t0 = time.time()
m = MASTERModel(n_epochs=25, seed=seed, **KW); m.fit(dl_tr); _, met = m.predict(dl_te)
line = 'seed %d 本机 RTX 5060 Ti 25 轮 RankIC %.6f IC %.6f %.0f 秒' % (seed, met['RIC'], met['IC'], time.time() - t0)
print(line); open('test_hw_output.txt', 'a', encoding='utf-8').write(line + '\n')
