"""对齐构造的 25 轮逐位检验（2026-09-24，审稿自查第 3 项），CSI300，seed 0，本机 GPU。
test_shared_init.py / test_extra_ffn.py 的 T2 只训练 1 轮；这里把同一检验跑满统一协议的 25 轮：
  B  原版 MASTER 训练 25 轮。
  G  行业图分支 + shared_init，门控固定 0，训练 25 轮 → 主干权重应与 B 逐位相同。
  F  纯容量分支 + shared_init，门控固定 0，训练 25 轮 → 主干权重（含解码层，键名映射）应与 B 逐位相同。
另记录 B 与 G、F 的测试集 RankIC（门控为 0 时应完全相同）。任一项不通过即退出码 1。
输出追加到 test_bitwise_25_output.txt。"""
import pickle, sys, time, torch, numpy as np
from master import MASTERModel
from industry_graph import IndustryGraph

KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, lr=1e-5, GPU=0, train_stop_loss_thred=-1.0,
          save_path='preSI', save_prefix='t25')
ig = IndustryGraph('industry_raw.csv', level=1)
GK = dict(industry_graph=ig, graph_kwargs=dict(row_normalize=False, self_loop=False), use_graph=True, graph_mode='gat')
N_EPOCH = 25
FAIL = []
LOG = open('test_bitwise_25_output.txt', 'a', encoding='utf-8')
def say(s):
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()
def check(name, ok, detail=''):
    say('  %s %s %s' % ('通过' if ok else '**不通过**', name, detail))
    if not ok: FAIL.append(name)
sd = lambda m: {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}
def freeze_gates(m):
    for mod in m.model.modules():
        if hasattr(mod, 'gate') and isinstance(mod.gate, torch.nn.Parameter): mod.gate.requires_grad_(False)

say('=== 25 轮逐位检验 %s ===' % time.strftime('%Y-%m-%d %H:%M'))
dl_tr = pickle.load(open('data/opensource/csi300_dl_train.pkl', 'rb'))
dl_te = pickle.load(open('data/opensource/csi300_dl_test.pkl', 'rb'))

t0 = time.time()
base = MASTERModel(n_epochs=N_EPOCH, seed=0, **KW); base.fit(dl_tr); B = sd(base)
pb, mb = base.predict(dl_te); pb = pb.values; del base; torch.cuda.empty_cache()
say('B 原版 MASTER 训练完成，%.0f 秒，测试 RankIC %.6f' % (time.time() - t0, mb['RIC']))

t0 = time.time()
g = MASTERModel(n_epochs=N_EPOCH, seed=0, gate_init=0.0, shared_init=True, **GK, **KW); freeze_gates(g)
g.fit(dl_tr); G = sd(g); pg, mg = g.predict(dl_te); pg = pg.values; del g; torch.cuda.empty_cache()
say('G 测试 RankIC %.6f' % mg['RIC'])
shared = [k for k in G if k in B]
d = max(float((G[k] - B[k]).abs().max()) for k in shared)
check('G 行业图分支（门控 0）25 轮后主干权重与原版逐位相同', d == 0.0, '最大差 %.2e（%d 个张量），%.0f 秒' % (d, len(shared), time.time() - t0))
check('G 测试集预测与原版逐位相同', np.array_equal(pb, pg, equal_nan=True))

t0 = time.time()
f = MASTERModel(n_epochs=N_EPOCH, seed=0, gate_init=0.0, shared_init=True, extra_ffn=True, **KW); freeze_gates(f)
f.fit(dl_tr); F = sd(f); pf, mf = f.predict(dl_te); pf = pf.values; del f; torch.cuda.empty_cache()
say('F 测试 RankIC %.6f' % mf['RIC'])
MAP = {k: ('layers.6' + k[len('layers.5'):] if k.startswith('layers.5.') else k) for k in B}
d = max(float((F[MAP[k]] - B[k]).abs().max()) for k in B)
check('F 纯容量分支（门控 0）25 轮后主干权重与原版逐位相同', d == 0.0, '最大差 %.2e（%d 个张量，含解码层），%.0f 秒' % (d, len(B), time.time() - t0))
check('F 测试集预测与原版逐位相同', np.array_equal(pb, pf, equal_nan=True))

say('结果：%s' % ('全部通过' if not FAIL else '不通过 %s' % FAIL))
sys.exit(1 if FAIL else 0)
