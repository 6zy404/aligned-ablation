"""共享初始化（--shared-init）的本机检验（2026-09-18），CSI300，seed 0：
  T0 回归：不开 shared_init 时，新 master.py 与改动前（master.py.bak0918）建出的图模型参数逐位相同，
     训练模式下同随机数状态的前向输出也逐位相同（GAT 的 dropout 路径未变）。
  T1 初值：开 shared_init 的图模型，主干参数与同种子原版 MASTER 逐位相同；建完后的全局随机数状态也相同。
  T2 训练等价：把门控固定为 0（gate_init=0 且不训练），图分支对输出的贡献恒为 0。
     此时若初始化、dropout 掩码、数据顺序都对齐，训练 1 轮后主干权重应与原版 MASTER 逐位相同。
  T3 对照：门控正常（0.1，可训练）时，训练 1 轮后与原版不同（图分支确实起作用）。
任一项不通过即退出码 1。"""
import importlib.util, pickle, sys, numpy as np, torch
from master import MASTERModel
from industry_graph import IndustryGraph

from importlib.machinery import SourceFileLoader
old = SourceFileLoader('master_old', 'master.py.bak0918').load_module()

KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, lr=1e-5, GPU=0, train_stop_loss_thred=-1.0,
          save_path='preSI', save_prefix='t')
ig = IndustryGraph('industry_raw.csv', level=1)
GK = dict(industry_graph=ig, graph_kwargs=dict(row_normalize=False, self_loop=False), use_graph=True, graph_mode='gat')
FAIL = []
def check(name, ok, detail=''):
    print('  %s %s %s' % ('通过' if ok else '**不通过**', name, detail), flush=True)
    if not ok: FAIL.append(name)
def sd(m): return {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}
def maxdiff(a, b, keys): return max(float((a[k] - b[k]).abs().max()) for k in keys)

print('T0 回归（不开 shared_init）')
a = MASTERModel(n_epochs=1, seed=0, gate_init=0.1, **GK, **KW); ra = torch.get_rng_state()
b = old.MASTERModel(n_epochs=1, seed=0, gate_init=0.1, **GK, **KW); rb = torch.get_rng_state()
A, B = sd(a), sd(b)
check('参数键相同', A.keys() == B.keys())
check('参数逐位相同', maxdiff(A, B, A.keys()) == 0.0, '最大差 %.1e' % maxdiff(A, B, A.keys()))
check('建完后随机数状态相同', torch.equal(ra, rb))
x = torch.randn(300, 8, 221, device=a.device); adj = (torch.rand(300, 300, device=a.device) < 0.05).float()
a.model.train(); b.model.train()
torch.manual_seed(123); ya = a.model(x, adj); torch.manual_seed(123); yb = b.model(x, adj)
check('训练模式前向逐位相同', torch.equal(ya, yb))
del a, b

print('T1 初值（开 shared_init）')
base = MASTERModel(n_epochs=1, seed=0, **KW); r_base = torch.get_rng_state(); B0 = sd(base)
g = MASTERModel(n_epochs=1, seed=0, gate_init=0.1, shared_init=True, **GK, **KW); r_g = torch.get_rng_state(); G0 = sd(g)
shared = [k for k in G0 if k in B0]
check('主干参数逐位相同', maxdiff(G0, B0, shared) == 0.0, '（%d 个张量）' % len(shared))
check('图分支独有参数', sorted(set(G0) - set(B0)) != [], str(sorted(set(G0) - set(B0))))
check('建完后随机数状态相同', torch.equal(r_base, r_g))
old_g = old.MASTERModel(n_epochs=1, seed=0, gate_init=0.1, **GK, **KW)
check('（对照）不共享时主干初值与原版不同', maxdiff(sd(old_g), B0, shared) > 0, '最大差 %.2e' % maxdiff(sd(old_g), B0, shared))
del base, g, old_g

print('T2 训练等价（门控固定 0，训练 1 轮）')
dl_tr = pickle.load(open('data/opensource/csi300_dl_train.pkl', 'rb'))
base = MASTERModel(n_epochs=1, seed=0, **KW); base.fit(dl_tr); B1 = sd(base)
g = MASTERModel(n_epochs=1, seed=0, gate_init=0.0, shared_init=True, **GK, **KW)
for m in g.model.modules():
    if hasattr(m, 'gate') and isinstance(m.gate, torch.nn.Parameter): m.gate.requires_grad_(False)
g.fit(dl_tr); G1 = sd(g)
d = maxdiff(G1, B1, shared)
check('1 轮后主干权重与原版 MASTER 逐位相同', d == 0.0, '最大差 %.2e' % d)
check('主干权重确实变了（不是没训练）', maxdiff(B1, B0, shared) > 0, '训练前后最大差 %.2e' % maxdiff(B1, B0, shared))

print('T3 对照（门控 0.1，可训练）')
g3 = MASTERModel(n_epochs=1, seed=0, gate_init=0.1, shared_init=True, **GK, **KW); g3.fit(dl_tr); G3 = sd(g3)
check('1 轮后与原版不同（图分支起作用）', maxdiff(G3, B1, shared) > 0, '最大差 %.2e' % maxdiff(G3, B1, shared))

print('\n结果：%s' % ('全部通过' if not FAIL else '不通过 %s' % FAIL))
sys.exit(1 if FAIL else 0)
