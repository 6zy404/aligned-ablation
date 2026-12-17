"""行业内去均值输入（--industry-demean）的本机检验（2026-09-29），CSI300，seed 0：
  T0 回归：不开去均值时，base_model 的去均值钩子不改变输入（逐位相同）；原版模型建出的参数与 master.py.bak0924 逐位相同。
  T1 去均值正确性：对测试集第一天的批次，去均值后 158 个个股特征在每个行业、每个时间步的均值 ≈ 0（|·|<1e-5），
     63 个市场特征逐位不变；行业内只有 1 只股票时该股票特征变为 0；查不到行业的股票不变。
  T2 配对性：开去均值的 MASTERModel 与原版 MASTERModel 同种子建出的参数逐位相同（架构相同、随机数消耗相同）。
  T3 端到端：去均值模型 fit 1 轮不报错，且训练后权重与原版 1 轮不同（输入确实变了）。
任一项不通过即退出码 1。"""
import pickle, sys, numpy as np, torch
from importlib.machinery import SourceFileLoader
from master import MASTERModel
from industry_graph import IndustryGraph
old = SourceFileLoader('master_old4', 'master.py.bak0924').load_module()
KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, lr=1e-5, GPU=0, train_stop_loss_thred=-1.0,
          save_path='preSI', save_prefix='tD')
FAIL = []
def check(n, ok, d=''):
    print('  %s %s %s' % ('通过' if ok else '**不通过**', n, d), flush=True)
    if not ok: FAIL.append(n)
sd = lambda m: {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}
md = lambda a, b, ks: max(float((a[k] - b[k]).abs().max()) for k in ks)
ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)

print('T0 回归')
base = MASTERModel(n_epochs=1, seed=0, **KW); b_old = old.MASTERModel(n_epochs=1, seed=0, **KW)
check('原版模型参数与改动前逐位相同', md(sd(base), sd(b_old), sd(base).keys()) == 0.0)
x = torch.randn(300, 8, 221, device=base.device, dtype=torch.float64)
check('不开去均值时钩子不改输入', torch.equal(base._demean_features(x, None), x))

print('T1 去均值正确性')
dl_te = pickle.load(open('data/opensource/csi300_dl_test.pkl', 'rb'))
loader = base._init_data_loader(dl_te, shuffle=False, drop_last=False); sampler = loader.sampler
data = torch.squeeze(next(iter(loader)), dim=0); feature = data[:, :, 0:-1].to(base.device)
dm = MASTERModel(n_epochs=1, seed=0, industry_demean=True, industry_graph=ig, **KW)
ind = dm._ind_for_batch(sampler, 0, feature.shape[0])
f2 = dm._demean_features(feature, ind)
check('市场特征逐位不变', torch.equal(f2[:, :, 158:], feature[:, :, 158:]))
worst = 0.0; single_ok = True
for g in ind.unique().tolist():
    if g == ig.n_industries: continue
    m = (ind == g)
    worst = max(worst, float(f2[m][:, :, :158].mean(0).abs().max()))
    if int(m.sum()) == 1: single_ok &= bool(f2[m][:, :, :158].abs().max() == 0)
check('每个行业每个时间步的特征均值为 0', worst < 1e-5, '最大 |均值| %.1e，行业数 %d' % (worst, len(ind.unique())))
check('单只股票的行业其特征为 0', single_ok)
unk = (ind == ig.n_industries)
check('查不到行业的股票不变（%d 只）' % int(unk.sum()), torch.equal(f2[unk], feature[unk]))
check('去均值确实改变了输入', not torch.equal(f2[:, :, :158], feature[:, :, :158]))

print('T2 配对性')
check('去均值模型与原版同种子初值逐位相同', md(sd(dm), sd(base), sd(base).keys()) == 0.0)
r0 = torch.get_rng_state(); _ = MASTERModel(n_epochs=1, seed=0, **KW); r1 = torch.get_rng_state()
_ = MASTERModel(n_epochs=1, seed=0, industry_demean=True, industry_graph=ig, **KW); r2 = torch.get_rng_state()
check('建模型消耗的随机数相同', torch.equal(r1, r2))

print('T3 端到端（各训练 1 轮）')
dl_tr = pickle.load(open('data/opensource/csi300_dl_train.pkl', 'rb'))
base.fit(dl_tr); B1 = sd(base)
dm.fit(dl_tr); D1 = sd(dm)
check('去均值模型 1 轮后与原版不同', md(D1, B1, B1.keys()) > 0, '最大差 %.2e' % md(D1, B1, B1.keys()))
_, m = dm.predict(dl_te); print('  去均值模型 1 轮测试 RankIC %.5f' % m['RIC'])
print('\n结果：%s' % ('全部通过' if not FAIL else '不通过 %s' % FAIL))
sys.exit(1 if FAIL else 0)
