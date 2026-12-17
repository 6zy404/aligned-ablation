"""纯容量模块（--extra-ffn）的本机逐位检验（2026-09-22），CSI300，seed 0。与 test_shared_init.py 同法：
  T0 回归：不开 extra_ffn 时，新 master.py 与改动前（master.py.bak0922）建出的模型逐位相同。
  T1 初值：开 extra_ffn + shared_init 时，主干 28 个张量（含解码层，键名已映射）与同种子原版 MASTER 逐位相同。
  T2 训练等价：门控固定 0（分支贡献恒为 0）训练 1 轮，主干权重与原版 MASTER 逐位相同。
  T3 对照：门控 0.1 可训练时，训练 1 轮后与原版不同。
任一项不通过即退出码 1。"""
import pickle, sys, torch
from importlib.machinery import SourceFileLoader
from master import MASTERModel
old = SourceFileLoader('master_old2', 'master.py.bak0922').load_module()

KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, lr=1e-5, GPU=0, train_stop_loss_thred=-1.0,
          save_path='preSI', save_prefix='t2')
FAIL = []
def check(n, ok, d=''):
    print('  %s %s %s' % ('通过' if ok else '**不通过**', n, d), flush=True)
    if not ok: FAIL.append(n)
sd = lambda m: {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}
md = lambda a, b, ks: max(float((a[k] - b[k]).abs().max()) for k in ks)

print('T0 回归（不开 extra_ffn）')
a = MASTERModel(n_epochs=1, seed=0, **KW); b = old.MASTERModel(n_epochs=1, seed=0, **KW)
A, B = sd(a), sd(b)
check('基线模型逐位相同', A.keys() == B.keys() and md(A, B, A.keys()) == 0.0)
del a, b

print('T1 初值（extra_ffn + shared_init）')
base = MASTERModel(n_epochs=1, seed=0, **KW); B0 = sd(base); r0 = torch.get_rng_state()
g = MASTERModel(n_epochs=1, seed=0, extra_ffn=True, shared_init=True, gate_init=0.1, **KW); G0 = sd(g); r1 = torch.get_rng_state()
MAP = {k: ('layers.6' + k[len('layers.5'):] if k.startswith('layers.5.') else k) for k in B0}
check('主干参数逐位相同', max(float((G0[MAP[k]] - B0[k]).abs().max()) for k in B0) == 0.0, '（%d 个张量，含解码层）' % len(B0))
check('建完后随机数状态相同', torch.equal(r0, r1))
g2 = MASTERModel(n_epochs=1, seed=0, extra_ffn=True, gate_init=0.1, **KW)   # 不共享
check('（对照）不共享时主干与原版不同', max(float((sd(g2)[MAP[k]] - B0[k]).abs().max()) for k in B0) > 0,
      '最大差 %.2e' % max(float((sd(g2)[MAP[k]] - B0[k]).abs().max()) for k in B0))
del base, g, g2

print('T2 训练等价（门控固定 0，训练 1 轮）')
dl = pickle.load(open('data/opensource/csi300_dl_train.pkl', 'rb'))
base = MASTERModel(n_epochs=1, seed=0, **KW); base.fit(dl); B1 = sd(base)
e = MASTERModel(n_epochs=1, seed=0, extra_ffn=True, shared_init=True, gate_init=0.0, **KW)
for m in e.model.modules():
    if hasattr(m, 'gate') and isinstance(m.gate, torch.nn.Parameter): m.gate.requires_grad_(False)
e.fit(dl); E1 = sd(e)
d = max(float((E1[MAP[k]] - B1[k]).abs().max()) for k in B1)
check('1 轮后主干与原版逐位相同', d == 0.0, '最大差 %.2e' % d)

print('T3 对照（门控 0.1 可训练）')
e3 = MASTERModel(n_epochs=1, seed=0, extra_ffn=True, shared_init=True, gate_init=0.1, **KW); e3.fit(dl); E3 = sd(e3)
d3 = max(float((E3[MAP[k]] - B1[k]).abs().max()) for k in B1)
check('1 轮后与原版不同（模块起作用）', d3 > 0, '最大差 %.2e' % d3)
print('\n结果：%s' % ('全部通过' if not FAIL else '不通过 %s' % FAIL))
sys.exit(1 if FAIL else 0)
