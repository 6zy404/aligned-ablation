"""两组新对照的本机检验（2026-09-24，审稿意见 #3 #7），CSI300，seed 0：
  T0 回归：不开新开关时，新 master.py/industry_graph.py 与改动前（*.bak0924）建出的原版与图模型参数逐位相同，
     训练模式前向逐位相同；随机图（daily）邻接矩阵逐位相同。
  T1 行业指示分支 + shared_init：主干参数与同种子原版 MASTER 逐位相同；建完后随机数状态相同；
     新增参数只有 ind_embed.*；参数量 = 775,041 + (n_ind+1)*256 + 1。
  T2 训练等价：门控固定 0 训练 1 轮，主干权重与原版逐位相同；门控 0.1 时不同。
  T3 固定随机分组（shuffle_mode=fixed）：每天度序列（排序后）与真图相同；同一批股票的相邻两天矩阵相同
     （daily 模式则不同）；与真图不同；行业内容确实被打乱（与真图的边重合率接近随机水平）。
  T4 index_for 与 industry_of 一致；查不到的股票下标为 n_industries。
任一项不通过即退出码 1。"""
import pickle, sys, numpy as np, torch
from importlib.machinery import SourceFileLoader
from master import MASTERModel
from industry_graph import IndustryGraph
old_ig = SourceFileLoader('industry_graph_old', 'industry_graph.py.bak0924').load_module()
old = SourceFileLoader('master_old3', 'master.py.bak0924').load_module()

KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, lr=1e-5, GPU=0, train_stop_loss_thred=-1.0,
          save_path='preSI', save_prefix='tX')
FAIL = []
def check(n, ok, d=''):
    print('  %s %s %s' % ('通过' if ok else '**不通过**', n, d), flush=True)
    if not ok: FAIL.append(n)
sd = lambda m: {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}
md = lambda a, b, ks: max(float((a[k] - b[k]).abs().max()) for k in ks)
nparam = lambda m: sum(p.numel() for p in m.model.parameters())

ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)
ig_old = old_ig.IndustryGraph('industry_raw.csv', level=1, verbose=False)
GK = dict(industry_graph=ig, graph_kwargs=dict(row_normalize=False, self_loop=False), use_graph=True, graph_mode='gat')

print('T0 回归')
a = MASTERModel(n_epochs=1, seed=0, **KW); b = old.MASTERModel(n_epochs=1, seed=0, **KW)
check('原版模型逐位相同', sd(a).keys() == sd(b).keys() and md(sd(a), sd(b), sd(a).keys()) == 0.0)
del a, b
a = MASTERModel(n_epochs=1, seed=0, gate_init=0.1, **GK, **KW)
b = old.MASTERModel(n_epochs=1, seed=0, gate_init=0.1, industry_graph=ig_old, graph_kwargs=GK['graph_kwargs'], use_graph=True, graph_mode='gat', **KW)
check('图模型逐位相同', sd(a).keys() == sd(b).keys() and md(sd(a), sd(b), sd(a).keys()) == 0.0)
x = torch.randn(300, 8, 221, device=a.device); adj = (torch.rand(300, 300, device=a.device) < 0.05).float()
a.model.train(); b.model.train()
torch.manual_seed(123); ya = a.model(x, adj); torch.manual_seed(123); yb = b.model(x, adj)
check('图模型训练模式前向逐位相同', torch.equal(ya, yb))
del a, b
dl_te = pickle.load(open('data/opensource/csi300_dl_test.pkl', 'rb'))
idx = dl_te.get_index(); dates = sorted(set(idx.get_level_values('datetime')))[:3]
day_insts = [list(idx[idx.get_level_values('datetime') == d].get_level_values('instrument')) for d in dates]
ig_r42 = IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=42)
ig_r42_old = old_ig.IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=42)
check('daily 随机图邻接矩阵逐位相同', all(np.array_equal(ig_r42.adj_for(i, d, as_tensor=False), ig_r42_old.adj_for(i, d, as_tensor=False)) for i, d in zip(day_insts, dates)))
check('真图邻接矩阵逐位相同', all(np.array_equal(ig.adj_for(i, d, as_tensor=False), ig_old.adj_for(i, d, as_tensor=False)) for i, d in zip(day_insts, dates)))

print('T1 行业指示分支 + shared_init')
base = MASTERModel(n_epochs=1, seed=0, **KW); B0 = sd(base); r0 = torch.get_rng_state()
g = MASTERModel(n_epochs=1, seed=0, industry_embed=True, shared_init=True, gate_init=0.1, industry_graph=ig, **KW); G0 = sd(g); r1 = torch.get_rng_state()
check('主干参数逐位相同', md(G0, B0, B0.keys()) == 0.0, '（%d 个张量）' % len(B0))
check('建完后随机数状态相同', torch.equal(r0, r1))
extra = sorted(set(G0) - set(B0))
check('新增参数只有 ind_embed.*', extra and all(k.startswith('ind_embed.') for k in extra), str(extra))
want = 775041 + (ig.n_industries + 1) * 256 + 1
check('参数量 %d' % want, nparam(g) == want, '实得 %d，n_industries=%d' % (nparam(g), ig.n_industries))
g2 = MASTERModel(n_epochs=1, seed=0, industry_embed=True, gate_init=0.1, industry_graph=ig, **KW)
check('（对照）不共享时主干与原版不同', md(sd(g2), B0, B0.keys()) > 0)
del g, g2

print('T2 训练等价（门控固定 0，训练 1 轮）')
dl_tr = pickle.load(open('data/opensource/csi300_dl_train.pkl', 'rb'))
base.fit(dl_tr); B1 = sd(base)
g = MASTERModel(n_epochs=1, seed=0, industry_embed=True, shared_init=True, gate_init=0.0, industry_graph=ig, **KW)
g.model.ind_embed.gate.requires_grad_(False); g.fit(dl_tr); G1 = sd(g)
check('1 轮后主干权重与原版逐位相同', md(G1, B1, B0.keys()) == 0.0, '最大差 %.2e' % md(G1, B1, B0.keys()))
check('主干确实训练了', md(B1, B0, B0.keys()) > 0)
g3 = MASTERModel(n_epochs=1, seed=0, industry_embed=True, shared_init=True, gate_init=0.1, industry_graph=ig, **KW); g3.fit(dl_tr)
check('门控 0.1 时 1 轮后与原版不同', md(sd(g3), B1, B0.keys()) > 0, '最大差 %.2e' % md(sd(g3), B1, B0.keys()))
del base, g, g3

print('T3 固定随机分组')
ig_f = IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=42, shuffle_mode='fixed')
ok_deg = ok_diff = ok_over = True; overlaps = []
for insts, d in zip(day_insts, dates):
    A = ig.adj_for(insts, d, as_tensor=False); F = ig_f.adj_for(insts, d, as_tensor=False)
    ok_deg &= np.array_equal(np.sort(A.sum(1)), np.sort(F.sum(1)))
    ok_diff &= not np.array_equal(A, F)
    overlaps.append((A * F).sum() / A.sum())
check('每天度序列与真图相同（行业个数与规模保持）', ok_deg)
check('与真图不同', ok_diff)
check('边重合率接近随机水平（<0.15）', max(overlaps) < 0.15, '重合率 %s' % ['%.3f' % o for o in overlaps])
# 同一批股票、不同日期：fixed 应相同，daily 应不同
F1 = ig_f.adj_for(day_insts[0], dates[0], as_tensor=False); F2 = ig_f.adj_for(day_insts[0], dates[1], as_tensor=False)
D1 = ig_r42.adj_for(day_insts[0], dates[0], as_tensor=False); D2 = ig_r42.adj_for(day_insts[0], dates[1], as_tensor=False)
check('同一批股票换日期：fixed 矩阵不变', np.array_equal(F1, F2))
check('同一批股票换日期：daily 矩阵改变', not np.array_equal(D1, D2))
# 换种子应得到不同分组
ig_f2 = IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=1, shuffle_mode='fixed')
check('换 shuffle_seed 后 fixed 分组不同', not np.array_equal(F1, ig_f2.adj_for(day_insts[0], dates[0], as_tensor=False)))

print('T4 index_for')
labs = ig.industry_of(day_insts[0], dates[0]); ind = ig.index_for(day_insts[0], dates[0]).numpy()
check('下标与标签一致', all((l is None and i == ig.n_industries) or (l is not None and ig.vocab[l] == i) for l, i in zip(labs, ind)),
      '缺失 %d 只，n_industries=%d' % (sum(l is None for l in labs), ig.n_industries))

print('\n结果：%s' % ('全部通过' if not FAIL else '不通过 %s' % FAIL))
sys.exit(1 if FAIL else 0)
