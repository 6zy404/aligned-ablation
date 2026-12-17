"""推理时换图检验（2026-09-18，开工前的方向检查，不需要训练）：
问题：核心结论「真实图 − 随机图 +0.0025」只用了一个打乱种子（42）。这里不重新训练，
只把已训练好的 16 个真实图模型在测试时换成不同打乱方式的假图，看成绩是否一致地下降。
  - 真实图：必须复现结果文件记录（容差 2e-4），否则停止。
  - 假图：打乱种子 42（训练随机图对照时用的）与 1、2、3、4、5（新的）。
  - 反向：16 个随机图模型（训练时用种子 42 的假图）在测试时换成真实图。
注意：这是「训练好的模型是否依赖真实行业结构」的辅助证据，不能代替重新训练的对照（测试时换图对模型是分布外输入）。
用法：python graph_swap_test.py --universe csi300|csi800，输出 graph_swap_{universe}.csv 与 graph_swap_output.txt（追加）。"""
import argparse, pickle, sys, numpy as np, pandas as pd, torch
from scipy import stats
from master import MASTERModel
from industry_graph import IndustryGraph

ap = argparse.ArgumentParser(); ap.add_argument('--universe', default='csi300', choices=['csi300', 'csi800'])
U = ap.parse_args().universe
BETA = {'csi300': 5, 'csi800': 2}[U]
RB = {'csi300': 'results_B', 'csi800': 'results_B800'}[U]
M, R = 'backup_server/model', 'backup_server'
SHUF = [42, 1, 2, 3, 4, 5]
out = open('graph_swap_output.txt', 'a', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

dl = pickle.load(open('data/opensource/%s_dl_test.pkl' % U, 'rb'))
def ric(weights, shuffle_seed):
    ig = IndustryGraph('industry_raw.csv', level=1, shuffle_seed=shuffle_seed)
    m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=BETA,
                    gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                    train_stop_loss_thred=0.95, save_path='model', save_prefix='x', industry_graph=ig,
                    graph_kwargs=dict(row_normalize=False, self_loop=False), use_graph=True, graph_mode='gat', gate_init=0.1)
    m.load_param(weights)
    _, met = m.predict(dl)
    del m; torch.cuda.empty_cache()
    return float(met['RIC'])

say('\n===== %s（beta=%d）=====' % (U, BETA))
rows = []
for s in range(16):
    w = M + '/%s_opensource_graph_gat_%d.pkl' % (U, s)
    rec = float(pd.read_csv('%s/%s/graph_gat_%d.csv' % (R, RB, s)).RankIC.iloc[0])
    r0 = ric(w, None)
    if abs(r0 - rec) > 2e-4:
        say('**真实图模型 seed %d 复现 %.6f 与记录 %.6f 不符，停止**' % (s, r0, rec)); sys.exit(1)
    row = dict(seed=s, model='real', real_graph=r0)
    for k in SHUF: row['shuf%d' % k] = ric(w, k)
    wr = M + '/%s_opensource_graph_gat_rand_%d.pkl' % (U, s)
    recr = float(pd.read_csv('%s/%s/graph_gat_rand_%d.csv' % (R, RB, s)).RankIC.iloc[0])
    rr42 = ric(wr, 42)
    if abs(rr42 - recr) > 2e-4:
        say('**随机图模型 seed %d 复现 %.6f 与记录 %.6f 不符，停止**' % (s, rr42, recr)); sys.exit(1)
    row['rand_model_own42'], row['rand_model_realgraph'] = rr42, ric(wr, None)
    rows.append(row)
    say('seed %2d 真实图 %.5f | 换假图 %s | 随机图模型：自身假图 %.5f，换真实图 %.5f' % (
        s, r0, ' '.join('%.5f' % row['shuf%d' % k] for k in SHUF), rr42, row['rand_model_realgraph']))
D = pd.DataFrame(rows); D.to_csv('graph_swap_%s.csv' % U, index=False)

say('\n真实图模型：测试时换成假图后 RankIC 的变化（换图 − 真实图，16 个种子配对）')
for k in SHUF:
    d = D['shuf%d' % k] - D.real_graph
    say('  打乱种子 %2d：均值 %+.5f，SD %.5f，下降的种子 %2d/16，t p=%.2g，Wilcoxon p=%.2g' % (
        k, d.mean(), d.std(ddof=1), (d < 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue))
M6 = D[['shuf%d' % k for k in SHUF]]
say('  6 种假图之间：各种子上 6 个成绩的 SD 平均 %.5f（对比：真实图模型跨种子 SD %.5f）' % (M6.std(axis=1, ddof=1).mean(), D.real_graph.std(ddof=1)))
d = D.rand_model_realgraph - D.rand_model_own42
say('随机图模型：测试时换成真实图 − 自身假图 均值 %+.5f，上升的种子 %d/16，t p=%.2g' % (d.mean(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue))
