"""拆分对齐（align_mode = full / init / stream）的本机检验（2026-10-12，实验 4），CSI300，seed 0，本机 GPU，短跑。
  T0 回归（只建模型，不训练）：新 master.py 与改动前（master.py.bak1012）相比——
     a. 不对齐的原版 MASTER、gat 图模型、纯容量模型：参数逐位相同，建完后 CPU 随机数状态相同；
     b. shared_init=True 的 gat / 纯容量 / 行业指示模型：参数逐位相同、CPU 随机数状态相同、分支私有生成器种子相同；
     c. align_mode='full' 与 shared_init=True（新代码）建出的 gat 与纯容量模型逐位相同（参数、CPU 状态、gen_seed）；
     d. 训练模式前向（同 CUDA 随机数状态）逐位相同：不对齐 gat、shared_init gat。
  T1 回归（训练 1 轮，门控 0.1 可训练）：新代码 align_mode='full' 的 gat 与旧代码 shared_init=True 的 gat，1 轮后全部参数逐位相同。
  T2 init：主干初值与同种子原版 MASTER 逐位相同，建完后 CPU 随机数状态相同；分支参数与 full 相同；分支 dropout 没有私有生成器。
  T3 stream：主干初值与原版 MASTER 不同（列出不同的张量），与不对齐的 gat 模型全部参数逐位相同、CPU 状态相同；
     分支 dropout 有私有生成器（种子 seed + 7919）。
  T4 dropout 掩码（门控冻结为 0，训练开头 K 个 batch，hook 记录主干每次 dropout 的掩码；掩码按调用前的 CUDA 随机数状态
     在全 1 张量上重放得到，并核对：重放消耗的随机数与真实调用相同、与真实输出在输入非零处一致）：
     full、stream 的主干掩码与原版 MASTER 逐次相同；init 在分支第一次 dropout 之前相同，之后逐次不同；
     init 的全部掩码（主干与分支）与不对齐 gat 模型逐次相同。补充：stream 门控 0.1 可训练时主干掩码仍与原版相同。
     （2026-10-12 审查补充）分支私有生成器：每次分支前向后记下其状态，full 与 stream（门控 0 与 0.1）逐次相同，
     每个 batch 前进一次；原版、init、不对齐 gat 不用私有生成器。
  T5 test_bitwise_25.py 的短版（N 轮，默认 2）：原版 MASTER、align_mode='full' 的图分支与纯容量分支（门控冻结 0），
     N 轮后主干权重与测试集预测逐位相同。
任一项不通过即退出码 1。输出追加到 test_align_split_output.txt（与本文件同目录）；训练权重写到 --save-dir
（默认新建的临时目录），不碰 preSI/ 与 model/。
用法：python test_align_split.py [--k-batches 6] [--epochs-short 2] [--save-dir DIR] [--skip T1,T5]"""
import argparse, hashlib, os, pickle, sys, tempfile, time
import numpy as np, torch
from torch import nn
from importlib.machinery import SourceFileLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from master import MASTERModel, GraphAttention, ExtraFFN
from industry_graph import IndustryGraph
old = SourceFileLoader('master_old_1012', os.path.join(HERE, 'master.py.bak1012')).load_module()

ap = argparse.ArgumentParser()
ap.add_argument('--k-batches', type=int, default=6)
ap.add_argument('--epochs-short', type=int, default=2)
ap.add_argument('--save-dir', type=str, default='')
ap.add_argument('--skip', type=str, default='', help='逗号分隔，如 T1,T5')
a = ap.parse_args()
SKIP = {x.strip() for x in a.skip.split(',') if x.strip()}
SAVE = a.save_dir or tempfile.mkdtemp(prefix='test_align_split_')
os.makedirs(SAVE, exist_ok=True)

KW = dict(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
          gate_input_start_index=158, gate_input_end_index=221, lr=1e-5, GPU=0, train_stop_loss_thred=-1.0,
          save_path=SAVE, save_prefix='tsplit')
ig = IndustryGraph(os.path.join(HERE, 'industry_raw.csv'), level=1, verbose=False)
GK = dict(industry_graph=ig, graph_kwargs=dict(row_normalize=False, self_loop=False), use_graph=True, graph_mode='gat')
IK = dict(industry_graph=ig, industry_embed=True)
FAIL = []
LOG = open(os.path.join(HERE, 'test_align_split_output.txt'), 'a', encoding='utf-8')


def say(s):
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def check(name, ok, detail=''):
    say('  %s %s %s' % ('通过' if ok else '**不通过**', name, detail))
    if not ok: FAIL.append(name)


sd = lambda m: {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}


def same_all(A, B):
    return A.keys() == B.keys() and all(torch.equal(A[k], B[k]) for k in A)


def gen_seeds(m):
    # 按类名找分支：旧模块（master.py.bak1012）有自己的 GraphAttention / ExtraFFN 类，isinstance 认不出
    return [getattr(x, 'gen_seed', None) for x in m.model.modules() if type(x).__name__ in ('GraphAttention', 'ExtraFFN')]


def freeze_gates(m):
    for mod in m.model.modules():
        if hasattr(mod, 'gate') and isinstance(mod.gate, torch.nn.Parameter): mod.gate.requires_grad_(False)


def build(cls, **kw):
    m = cls(n_epochs=1, seed=0, **kw)
    return m, torch.get_rng_state()


say('=== 拆分对齐检验 %s  torch %s  %s  K=%d  短版轮数=%d ===' % (
    time.strftime('%Y-%m-%d %H:%M'), torch.__version__, torch.cuda.get_device_name(0), a.k_batches, a.epochs_short))

# ---------------------------------------------------------------- T0 回归（建模型）
say('T0 回归：新 master.py 与改动前（master.py.bak1012）')
for name, kw in (('原版 MASTER', dict(**KW)),
                 ('gat 不对齐', dict(gate_init=0.1, **GK, **KW)),
                 ('纯容量 不对齐', dict(gate_init=0.1, extra_ffn=True, **KW)),
                 ('gat shared_init', dict(gate_init=0.1, shared_init=True, **GK, **KW)),
                 ('纯容量 shared_init', dict(gate_init=0.1, shared_init=True, extra_ffn=True, **KW)),
                 ('行业指示 shared_init', dict(gate_init=0.1, shared_init=True, **IK, **KW))):
    mn, rn = build(MASTERModel, **kw); mo, ro = build(old.MASTERModel, **kw)
    c = (same_all(sd(mn), sd(mo)), torch.equal(rn, ro), gen_seeds(mn) == gen_seeds(mo))
    check('%s：参数逐位相同、CPU 状态相同、gen_seed 相同' % name, all(c),
          '（%d 个张量，gen_seed 新 %s / 旧 %s；三项 %s）' % (len(sd(mn)), gen_seeds(mn), gen_seeds(mo), c))
    del mn, mo
for name, kw in (('gat', dict(gate_init=0.1, **GK, **KW)), ('纯容量', dict(gate_init=0.1, extra_ffn=True, **KW))):
    m1, r1 = build(MASTERModel, shared_init=True, **kw); m2, r2 = build(MASTERModel, align_mode='full', **kw)
    check("%s：align_mode='full' 与 shared_init=True 建出的模型逐位相同" % name,
          same_all(sd(m1), sd(m2)) and torch.equal(r1, r2) and gen_seeds(m1) == gen_seeds(m2) and m2.align_mode == 'full'
          and m1.align_mode == 'full', 'gen_seed %s' % gen_seeds(m2))
    del m1, m2
x = torch.randn(300, 8, 221, device='cuda:0'); adj = (torch.rand(300, 300, device='cuda:0') < 0.05).float()
for name, kw in (('gat 不对齐', dict(gate_init=0.1, **GK, **KW)), ('gat shared_init', dict(gate_init=0.1, shared_init=True, **GK, **KW))):
    mn, _ = build(MASTERModel, **kw); mo, _ = build(old.MASTERModel, **kw)
    mn.model.train(); mo.model.train()
    torch.manual_seed(123); yn = mn.model(x, adj); torch.manual_seed(123); yo = mo.model(x, adj)
    check('%s：训练模式前向逐位相同' % name, torch.equal(yn, yo))
    del mn, mo

dl_tr = pickle.load(open(os.path.join(HERE, 'data/opensource/csi300_dl_train.pkl'), 'rb'))

# ---------------------------------------------------------------- T1 回归（训练 1 轮）
if 'T1' not in SKIP:
    say("T1 回归：align_mode='full'（新）与 shared_init=True（旧）的 gat，门控 0.1 可训练，训练 1 轮")
    t0 = time.time()
    mn = MASTERModel(n_epochs=1, seed=0, gate_init=0.1, align_mode='full', **GK, **KW); mn.fit(dl_tr); N1 = sd(mn); del mn
    mo = old.MASTERModel(n_epochs=1, seed=0, gate_init=0.1, shared_init=True, **GK, **KW); mo.fit(dl_tr); O1 = sd(mo); del mo
    torch.cuda.empty_cache()
    dmax = max(float((N1[k] - O1[k]).abs().max()) for k in N1)
    check('1 轮后全部参数逐位相同（含分支与门控）', same_all(N1, O1), '最大差 %.2e，门控 %.6f，%.0f 秒' % (
        dmax, float(N1['layers.3.gate']), time.time() - t0))

# ---------------------------------------------------------------- T2 / T3 初值
say('T2 / T3 初值')
B0m, rB = build(MASTERModel, **KW); B0 = sd(B0m); del B0m
Fm, rF = build(MASTERModel, gate_init=0.0, align_mode='full', **GK, **KW); F0 = sd(Fm)
Im, rI = build(MASTERModel, gate_init=0.0, align_mode='init', **GK, **KW); I0 = sd(Im)
Pm, rP = build(MASTERModel, gate_init=0.0, **GK, **KW); P0 = sd(Pm)
Sm, rS = build(MASTERModel, gate_init=0.0, align_mode='stream', **GK, **KW); S0 = sd(Sm)
bb = [k for k in B0]                       # 主干张量（基线的全部张量）
br = sorted(set(I0) - set(B0))             # 分支独有张量
check('init：主干初值与原版 MASTER 逐位相同', all(torch.equal(I0[k], B0[k]) for k in bb), '（%d 个张量）' % len(bb))
check('init：建完后 CPU 随机数状态与原版相同', torch.equal(rI, rB))
check('init：分支参数与 full 逐位相同', all(torch.equal(I0[k], F0[k]) for k in br), str(br))
check('init：分支 dropout 没有私有生成器', gen_seeds(Im) == [None] and Im.shared_init and Im.align_mode == 'init', str(gen_seeds(Im)))
diff = [k for k in bb if not torch.equal(S0[k], B0[k])]
check('stream：主干初值与原版 MASTER 不同', len(diff) > 0, '（%d/%d 个张量不同：%s）' % (len(diff), len(bb), ', '.join(diff)))
check('stream：全部参数与不对齐 gat 模型逐位相同', same_all(S0, P0))
check('stream：建完后 CPU 随机数状态与不对齐 gat 模型相同', torch.equal(rS, rP))
check('stream：分支 dropout 用私有生成器（seed + 7919）', gen_seeds(Sm) == [7919] and not Sm.shared_init, str(gen_seeds(Sm)))
check('full：分支 dropout 用私有生成器（seed + 7919）', gen_seeds(Fm) == [7919], str(gen_seeds(Fm)))
del Fm, Im, Pm, Sm


# ---------------------------------------------------------------- T4 dropout 掩码
class _Stop(Exception):
    pass


def record_masks(m, K):
    """用 m 自己的 train_epoch 跑训练开头 K 个 batch，返回每次 dropout 调用的 (batch, 模块名, 主干/分支, 形状, 掩码摘要)。"""
    dev = m.device
    in_branch = {id(d) for mod in m.model.modules() if isinstance(mod, (GraphAttention, ExtraFFN))
                 for d in mod.modules() if isinstance(d, nn.Dropout)}
    ev, st, cnt, hs = [], {}, [0], []
    # 2026-10-12 审查补充：分支走私有生成器时不经过 nn.Dropout，上面的掩码钩子看不到它；这里在分支每次前向之后
    # 记下私有生成器的状态（种子 + 偏移）与输入形状，用来核对 full 与 stream 的分支掩码逐次相同、私有生成器确实被用到。
    pg = []
    for mod in m.model.modules():
        if isinstance(mod, (GraphAttention, ExtraFFN)):
            def gpost(mod, inp, out):
                if mod.training and mod.gen_seed is not None:
                    assert mod._gen is not None, '分支设了 gen_seed，前向后却没有私有生成器'
                    pg.append((cnt[0], tuple(inp[0].shape), hashlib.sha1(mod._gen.get_state().numpy().tobytes()).hexdigest()))
            hs.append(mod.register_forward_hook(gpost))
    for name, mod in m.model.named_modules():
        if not isinstance(mod, nn.Dropout):
            continue
        kind = 'br' if id(mod) in in_branch else 'bb'

        def pre(mod, inp, name=name):
            st[name] = torch.cuda.get_rng_state(dev)

        def post(mod, inp, out, name=name, kind=kind):
            if not mod.training or mod.p == 0:
                return
            x = inp[0].detach()
            after = torch.cuda.get_rng_state(dev)
            torch.cuda.set_rng_state(st[name], dev)
            with torch.no_grad():
                mk = nn.functional.dropout(torch.ones_like(x), mod.p, True) != 0
            replay_end = torch.cuda.get_rng_state(dev)
            torch.cuda.set_rng_state(after, dev)
            assert torch.equal(replay_end, after), ('重放消耗的随机数与真实调用不同', name)
            nz = x != 0
            assert torch.equal((out.detach() != 0)[nz], mk[nz]), ('重放掩码与真实输出不一致', name)
            ev.append((cnt[0], name, kind, tuple(mk.shape), hashlib.sha1(mk.cpu().numpy().tobytes()).hexdigest()))
        hs += [mod.register_forward_pre_hook(pre), mod.register_forward_hook(post)]

    def top(mod, inp, out):
        cnt[0] += 1
        if cnt[0] >= K:
            raise _Stop()
    hs.append(m.model.register_forward_hook(top))
    loader = m._init_data_loader(dl_tr, shuffle=True, drop_last=True)   # 与 fit() 第 1 轮相同
    try:
        m.train_epoch(loader)
        raise AssertionError('训练集不足 K 个 batch')
    except _Stop:
        pass
    finally:
        for h in hs: h.remove()
    return ev, pg


K = a.k_batches
say('T4 dropout 掩码（训练开头 %d 个 batch）' % K)


def arm(frozen=True, **kw):
    m = MASTERModel(n_epochs=1, seed=0, **kw)
    if frozen: freeze_gates(m)
    ev, pg = record_masks(m, K); del m; torch.cuda.empty_cache()
    return ev, pg


EB, GB = arm(**KW)
EF, GF = arm(gate_init=0.0, align_mode='full', **GK, **KW)
ES, GS = arm(gate_init=0.0, align_mode='stream', **GK, **KW)
EI, GI = arm(gate_init=0.0, align_mode='init', **GK, **KW)
EP, GP = arm(gate_init=0.0, **GK, **KW)
ES1, GS1 = arm(frozen=False, gate_init=0.1, align_mode='stream', **GK, **KW)
bbo = lambda ev: [e for e in ev if e[2] == 'bb']
nbr = lambda ev: sum(e[2] == 'br' for e in ev)
say('  原版 MASTER：%d 次 dropout 调用（每 batch %d 次）' % (len(EB), len(EB) // K))
check('原版 MASTER 没有分支 dropout', nbr(EB) == 0 and len(EB) > 0)
check('full：主干掩码与原版逐次相同', bbo(EF) == EB, '（%d 次；分支走私有生成器，全局流上无分支调用：%d）' % (len(bbo(EF)), nbr(EF)))
check('stream（门控 0）：主干掩码与原版逐次相同', bbo(ES) == EB and nbr(ES) == 0, '（%d 次）' % len(bbo(ES)))
check('stream（门控 0.1 可训练）：主干掩码仍与原版逐次相同', bbo(ES1) == EB and nbr(ES1) == 0, '（%d 次）' % len(bbo(ES1)))
i_br = next(i for i, e in enumerate(EI) if e[2] == 'br')
pre_bb = [e for e in EI[:i_br] if e[2] == 'bb']
post_bb = [e for e in EI[i_br:] if e[2] == 'bb']
n0 = len(pre_bb)
first_after = post_bb[0], EB[n0]
same_after = sum(x[1:4] == y[1:4] and x[4] == y[4] for x, y in zip(post_bb, EB[n0:]))
check('init：分支第一次 dropout（%s，batch %d）之前的 %d 次主干掩码与原版相同' % (EI[i_br][1], EI[i_br][0], n0),
      n0 > 0 and pre_bb == EB[:n0])
check('init：其后第一次主干掩码（%s）与原版不同' % first_after[0][1],
      first_after[0][1:4] == first_after[1][1:4] and first_after[0][4] != first_after[1][4])
check('init：其后的主干掩码逐次都与原版不同', same_after == 0 and len(post_bb) == len(EB) - n0,
      '（%d 次中相同 %d 次；分支调用 %d 次）' % (len(post_bb), same_after, nbr(EI)))
check('init：全部掩码（主干与分支）与不对齐 gat 模型逐次相同', EI == EP, '（%d 次）' % len(EI))
# 2026-10-12 审查补充：分支私有生成器（full / stream 的分支掩码）
check('原版、init、不对齐 gat 都不用私有生成器', GB == [] and GI == [] and GP == [], '（%d / %d / %d 次）' % (len(GB), len(GI), len(GP)))
check('full：分支每个 batch 用私有生成器一次，且每次都前进', len(GF) == K and len({h for _, _, h in GF}) == K,
      '（%d 次，不同状态 %d 个）' % (len(GF), len({h for _, _, h in GF})))
check('stream 与 full 的分支私有生成器逐次相同（同种子、同形状，即分支掩码相同）', GS == GF and GS1 == GF,
      '（门控 0：%d 次；门控 0.1 可训练：%d 次）' % (len(GS), len(GS1)))

# ---------------------------------------------------------------- T5 25 轮检验的短版
if 'T5' not in SKIP:
    N = a.epochs_short
    say("T5 test_bitwise_25.py 短版：align_mode='full'，门控冻结 0，训练 %d 轮" % N)
    dl_te = pickle.load(open(os.path.join(HERE, 'data/opensource/csi300_dl_test.pkl'), 'rb'))
    t0 = time.time()
    b = MASTERModel(**dict(KW, n_epochs=N), seed=0); b.fit(dl_tr); B = sd(b)
    pb, mb = b.predict(dl_te); pb = pb.values; del b; torch.cuda.empty_cache()
    say('  B 原版 MASTER：测试 RankIC %.6f，%.0f 秒' % (mb['RIC'], time.time() - t0))
    t0 = time.time()
    g = MASTERModel(**dict(KW, n_epochs=N), seed=0, gate_init=0.0, align_mode='full', **GK); freeze_gates(g)
    g.fit(dl_tr); G = sd(g); pg, mg = g.predict(dl_te); pg = pg.values; del g; torch.cuda.empty_cache()
    d = max(float((G[k] - B[k]).abs().max()) for k in B)
    check('G 图分支（full，门控 0）%d 轮后主干权重与原版逐位相同' % N, all(torch.equal(G[k], B[k]) for k in B),
          '最大差 %.2e（%d 个张量），RankIC %.6f，%.0f 秒' % (d, len(B), mg['RIC'], time.time() - t0))
    check('G 测试集预测与原版逐位相同', np.array_equal(pb, pg, equal_nan=True))
    t0 = time.time()
    f = MASTERModel(**dict(KW, n_epochs=N), seed=0, gate_init=0.0, align_mode='full', extra_ffn=True); freeze_gates(f)
    f.fit(dl_tr); F = sd(f); pf, mf = f.predict(dl_te); pf = pf.values; del f; torch.cuda.empty_cache()
    MAP = {k: ('layers.6' + k[len('layers.5'):] if k.startswith('layers.5.') else k) for k in B}
    d = max(float((F[MAP[k]] - B[k]).abs().max()) for k in B)
    check('F 纯容量分支（full，门控 0）%d 轮后主干权重与原版逐位相同' % N, all(torch.equal(F[MAP[k]], B[k]) for k in B),
          '最大差 %.2e（%d 个张量，含解码层），RankIC %.6f，%.0f 秒' % (d, len(B), mf['RIC'], time.time() - t0))
    check('F 测试集预测与原版逐位相同', np.array_equal(pb, pf, equal_nan=True))

say('结果：%s（跳过 %s）' % ('全部通过' if not FAIL else '不通过 %s' % FAIL, sorted(SKIP) or '无'))
sys.exit(1 if FAIL else 0)
