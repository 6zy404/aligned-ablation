"""GAT 分支的四项验证。全部在假数据上跑,不碰真实 pkl。"""
import torch, numpy as np
from master import MASTER

torch.manual_seed(0)
N, T, D = 40, 8, 221
CFG = dict(d_feat=158, d_model=64, t_nhead=4, s_nhead=2,
           T_dropout_rate=0.0, S_dropout_rate=0.0,
           gate_input_start_index=158, gate_input_end_index=221, beta=5)

x = torch.randn(N, T, D)
# 造一张有孤立点的图:前 30 只分 3 个行业,后 10 只没有同行
adj = torch.zeros(N, N)
for g in range(3):
    idx = torch.arange(g * 10, (g + 1) * 10)
    adj[idx[:, None], idx[None, :]] = 1.0
adj.fill_diagonal_(0.0)
iso = int((adj.sum(1) == 0).sum())
print('图: %d 只股票, %d 只是孤立点(没有同行)\n' % (N, iso))

m = MASTER(use_graph=True, graph_mode='gat', gate_init=0.0, **CFG).eval()

# A. 门控初始为 0 -> 加不加图,输出必须完全相同
with torch.no_grad():
    a = m(x, adj); b = m(x, None)
d = (a - b).abs().max().item()
print('A. 门控=0 时 有图 vs 无图 最大逐元素差异: %.3e  -> %s' % (d, 'OK' if d == 0 else '失败!'))

# B. 门控非 0 -> 输出必须改变
with torch.no_grad():
    for layer in m.layers:
        if hasattr(layer, 'gate'): layer.gate.fill_(0.5)
    c = m(x, adj)
d2 = (c - a).abs().max().item()
print('B. 门控=0.5 时与门控=0 的差异: %.3e  -> %s (必须 > 0)' % (d2, 'OK' if d2 > 0 else '失败!'))

# C. 输出无 NaN(孤立点靠自环兜住)
print('C. 输出含 NaN: %s  -> %s' % (bool(torch.isnan(c).any()), 'OK' if not torch.isnan(c).any() else '失败!'))

# D. 梯度能通到门控和 GAT 参数
for gi in [0.0, 0.1]:
    m2 = MASTER(use_graph=True, graph_mode='gat', gate_init=gi, **CFG)
    m2(x, adj).sum().backward()
    for layer in m2.layers:
        if hasattr(layer, 'gate'):
            gg, ww = layer.gate.grad, layer.gat.W.weight.grad
    print('D. gate_init=%.1f -> 门控梯度 %.3e, GAT 权重梯度 %.3e  %s'
          % (gi, gg.abs().item(), ww.abs().max().item(),
             'OK' if ww.abs().max().item() > 0 else '<- GAT 首步收不到梯度'))
m2 = MASTER(use_graph=True, graph_mode='gat', **CFG)
m2(x, adj).sum().backward()
g = w = None
for layer in m2.layers:
    if hasattr(layer, 'gate'):
        g = layer.gate.grad
        w = layer.gat.W.weight.grad
print('D. 门控梯度: %s' % ('None' if g is None else '%.3e' % g.abs().item()))
print('   GAT 权重梯度: %s  -> %s' % ('None' if w is None else '%.3e' % w.abs().max().item(),
      'OK' if g is not None and g.abs().item() > 0 else '失败! 梯度没通到门控'))

# E. state_dict:use_graph=False 时不能多出任何键
torch.manual_seed(0); k0 = set(MASTER(use_graph=False, **CFG).state_dict())
torch.manual_seed(0); k1 = set(MASTER(use_graph=True, graph_mode='gat', **CFG).state_dict())
print('\nE. use_graph=False 的键数 %d;gat 模式多出 %d 个键: %s'
      % (len(k0), len(k1 - k0), sorted(x.split('.')[-2] + '.' + x.split('.')[-1] for x in (k1 - k0))))
