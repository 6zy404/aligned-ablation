"""换主干检验对齐构造的本机逐位检验(2026-10-12,意见第 5 项),CSI300,seed 0,本机 GPU,训练集取前 300 天、3 轮。
与 test_shared_init.py / test_extra_ffn.py / test_bitwise_25.py 同法,对象换成 baselines.py 的 GRU / Transformer:
  T0 回归(默认参数 = 原行为):
     a) 6 个配置(lstm/gru/transformer × 158/221)新 baselines.py 与改动前副本 baselines.py.bak1012 建出的参数逐位相同,
        建完后的 torch CPU / numpy 随机数状态相同,训练模式前向(含 Transformer 的 dropout)逐位相同(CPU);
     b) gru221 / transformer221 / gru158 在真实数据子集上训练 3 轮:新旧代码的权重、测试集预测、RankIC、
        训练后 CPU / numpy 随机数状态全部逐位相同(同时说明训练本身可重复)。
  T1 初值(只建网络,CPU,seed 0 与 5):
     对齐:主干张量与同种子基线逐位相同,扩展多出的键恰好是 head.ffn.* 的 7 个,建完后 CPU 随机数状态与基线相同,
           分支私有生成器种子 = seed + 7919;
     不对齐:与基线不同的主干张量恰好是输出层 head.fc.*(分支先于输出层建),建完后 CPU 随机数状态与基线不同。
  T2 训练等价(门控固定 0,训练 3 轮):对齐扩展的主干权重、测试集预测、RankIC 与基线逐位相同;
     训练后 CPU / numpy 随机数状态与基线相同;并数出训练期间从 CPU 流取了几个数,核对它们落在扩展网络建主干时
     用掉、随后被基线覆盖的那一段里(附录 A「No reuse of random numbers」)。
  T3 对照:不对齐(门控固定 0)训练后与基线不同;对齐、门控 0.1 可训练时与基线不同(分支确实起作用)。
  T4(2026-10-12 审查补充,gru221 / transformer221):对齐初值但分支 dropout 改回全局 CUDA 流、门控固定 0:
     GRU 上与基线逐位相同(主干没有 dropout,分支占用全局流不影响主干,不对齐在 GRU 上只剩初值一条途径);
     Transformer 上与基线不同(主干 dropout 掩码被错开)。
任一项不通过即退出码 1。输出追加到 test_backbone_ffn_output.txt。
用法:在 MASTER/ 下 PYTHONIOENCODING=utf-8 python test_backbone_ffn.py [--quick]
(--quick 只做 T0a 与 T1,不用 GPU)。"""
import os, sys, pickle, time, tempfile
from importlib.machinery import SourceFileLoader
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines import BaselineModel, BRANCH_GEN_OFFSET
old = SourceFileLoader('baselines_old1012', 'baselines.py.bak1012').load_module()

QUICK = '--quick' in sys.argv
N_DAYS_TR, EPOCHS, SEED = 300, 3, 0
SAVE = os.path.join(tempfile.gettempdir(), 'test_backbone_ffn')
os.makedirs(SAVE, exist_ok=True)
FAIL = []
LOG = open('test_backbone_ffn_output.txt', 'a', encoding='utf-8')


def say(s):
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def check(name, ok, detail=''):
    say('  %s %s %s' % ('通过' if ok else '**不通过**', name, detail))
    if not ok:
        FAIL.append(name)


sd = lambda m: {k: v.detach().cpu().clone() for k, v in m.model.state_dict().items()}


def maxdiff(a, b, keys):
    return max(float((a[k].float() - b[k].float()).abs().max()) for k in keys) if keys else 0.0


def np_state_equal(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def cfg(gpu, **kw):
    return dict(n_epochs=EPOCHS, lr=1e-5, GPU=gpu, seed=SEED, train_stop_loss_thred=-1.0,
                save_path=SAVE, save_prefix='t', **kw)


def gap32(start, end, limit):
    """从 CPU 随机数状态 start 起逐个取 32 位数,数到 end 为止要几个;limit 内到不了返回 None。不改变调用后的全局状态。"""
    keep = torch.get_rng_state()
    torch.set_rng_state(start)
    n = None
    for i in range(limit + 1):
        if torch.equal(torch.get_rng_state(), end):
            n = i; break
        torch.empty((), dtype=torch.int32).random_()
    torch.set_rng_state(keep)
    return n


say('=== 换主干对齐构造检验 %s（%s）===' % (time.strftime('%Y-%m-%d %H:%M'), 'quick' if QUICK else 'full'))
say('torch %s  CUDA %s  cuDNN %s  GPU %s' % (torch.__version__, torch.version.cuda, torch.backends.cudnn.version(),
                                            torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'))

# ------------------------------------------------------------------ T0a 建网络回归(CPU)
say('T0a 回归:默认参数建出的网络与改动前逐位相同(CPU)')
x = torch.randn(64, 8, 221)
for arch in ('lstm', 'gru', 'transformer'):
    for d in (158, 221):
        a = BaselineModel(arch, d_feat=d, **cfg(None)); ra, na = torch.get_rng_state(), np.random.get_state()
        b = old.BaselineModel(arch, d_feat=d, **cfg(None)); rb, nb = torch.get_rng_state(), np.random.get_state()
        A, B = sd(a), sd(b)
        ok = list(A) == list(B) and maxdiff(A, B, list(A)) == 0.0
        a.model.train(); b.model.train()
        torch.manual_seed(123); ya = a.model(x); torch.manual_seed(123); yb = b.model(x)
        check('%s%d 键与参数逐位相同、建完后随机数状态相同、训练模式前向相同' % (arch, d),
              ok and torch.equal(ra, rb) and np_state_equal(na, nb) and torch.equal(ya, yb),
              '（%d 个张量，%s 个参数）' % (len(A), '{:,}'.format(sum(p.numel() for p in a.model.parameters()))))
        assert a.get_gate() is None

# ------------------------------------------------------------------ T1 初值(CPU)
say('T1 初值:对齐 / 不对齐扩展与同种子基线(CPU，seed 0 与 5)')
for arch, d in (('gru', 221), ('transformer', 221), ('gru', 158), ('lstm', 221)):
    for s in (0, 5):
        kw = cfg(None); kw['seed'] = s
        base = BaselineModel(arch, d_feat=d, **kw); B0 = sd(base); r_b = torch.get_rng_state()
        al = BaselineModel(arch, d_feat=d, extra_ffn=True, shared_init=True, **kw); A0 = sd(al); r_a = torch.get_rng_state()
        un = BaselineModel(arch, d_feat=d, extra_ffn=True, **kw); U0 = sd(un); r_u = torch.get_rng_state()
        extra = sorted(set(A0) - set(B0))
        nb = sum(p.numel() for p in base.model.parameters()); na = sum(p.numel() for p in al.model.parameters())
        ffn = al.model.head.ffn
        check('%s%d seed %d 对齐：主干 %d 个张量逐位相同，多出的键恰为分支 7 个，建完后 CPU 状态相同，私有种子 %d' % (
              arch, d, s, len(B0), s + BRANCH_GEN_OFFSET),
              maxdiff(A0, B0, list(B0)) == 0.0 and extra == al.branch_keys and len(extra) == 7
              and all(k.startswith('head.ffn.') for k in extra) and torch.equal(r_a, r_b)
              and ffn.gen_seed == s + BRANCH_GEN_OFFSET and abs(al.get_gate() - 0.1) < 1e-7,
              '（参数 %s -> %s，+%s）' % ('{:,}'.format(nb), '{:,}'.format(na), '{:,}'.format(na - nb)))
        diff_keys = sorted(k for k in B0 if not torch.equal(U0[k], B0[k]))
        check('%s%d seed %d 不对齐：与基线不同的主干张量恰为输出层 %s，建完后 CPU 状态不同，分支 dropout 用全局流' % (
              arch, d, s, diff_keys), diff_keys == ['head.fc.bias', 'head.fc.weight'] and not torch.equal(r_u, r_b)
              and un.model.head.ffn.gen_seed is None)
        del base, al, un

if QUICK:
    say('结果（quick）：%s' % ('全部通过' if not FAIL else '不通过 %s' % FAIL))
    sys.exit(1 if FAIL else 0)

# ------------------------------------------------------------------ 数据
class DaySubset:
    """TSDataSampler 的前 n_days 天。行按日期连续排列（DailyBatchSamplerRandom 已断言），所以就是前 R 行。"""

    def __init__(self, ds, n_days):
        idx = ds.get_index()
        dates = np.asarray(idx.get_level_values('datetime'))
        u = np.unique(dates)
        R = int(np.searchsorted(dates, u[n_days], side='left')) if n_days < len(u) else len(dates)
        assert (np.unique(dates[:R]) == u[:n_days]).all() and (dates[R:] > u[n_days - 1]).all()
        self.ds, self.R, self._index = ds, R, idx[:R]

    def get_index(self):
        return self._index

    def __len__(self):
        return self.R

    def __getitem__(self, i):
        assert np.max(i) < self.R
        return self.ds[i]


t0 = time.time()
dl_tr = DaySubset(pickle.load(open('data/opensource/csi300_dl_train.pkl', 'rb')), N_DAYS_TR)
dl_va = pickle.load(open('data/opensource/csi300_dl_valid.pkl', 'rb'))
dl_te = pickle.load(open('data/opensource/csi300_dl_test.pkl', 'rb'))
assert 'MASTER_TEST_START' not in os.environ, '本检验按默认 619 天口径算指标'
say('数据：训练集前 %d 天（%d 行），完整验证集与测试集；%.0f 秒' % (N_DAYS_TR, len(dl_tr), time.time() - t0))


def train(cls, arch, d, private=True, **kw):
    t = time.time()
    torch.cuda.empty_cache()
    m = cls(arch, d_feat=d, **cfg(0, **kw))
    s1 = torch.get_rng_state()
    if kw.get('gate_init', 0.1) == 0.0:
        m.model.head.ffn.gate.requires_grad_(False)
    if not private:
        # 2026-10-12 审查补充（T4 用）：去掉分支的私有生成器，分支 dropout 改回全局 CUDA 流（item 4 的 init 模式）
        m.model.head.ffn.gen_seed = None
    m.fit(dl_tr, dl_va)
    r_end, n_end = torch.get_rng_state(), np.random.get_state()
    p, met = m.predict(dl_te)
    out = dict(W=sd(m), P=p.values.copy(), ric=met['RIC'], s1=s1, r_end=r_end, n_end=n_end,
               gate=m.get_gate() if hasattr(m, 'get_gate') else None, sec=time.time() - t)
    del m
    return out


for arch, d in (('gru', 221), ('transformer', 221), ('gru', 158)):
    tag = '%s%d' % (arch, d)
    say('--- %s：训练 %d 轮（前 %d 天），seed %d ---' % (tag, EPOCHS, N_DAYS_TR, SEED))
    Bo = train(old.BaselineModel, arch, d)
    Bn = train(BaselineModel, arch, d)
    say('  基线 RankIC（619 天）旧 %.10f / 新 %.10f，%.0f + %.0f 秒' % (Bo['ric'], Bn['ric'], Bo['sec'], Bn['sec']))
    keys = list(Bn['W'])
    check('T0b %s 新旧代码训练后权重逐位相同' % tag, list(Bo['W']) == keys and maxdiff(Bo['W'], Bn['W'], keys) == 0.0,
          '最大差 %.2e（%d 个张量）' % (maxdiff(Bo['W'], Bn['W'], keys), len(keys)))
    check('T0b %s 新旧代码测试集预测与 RankIC 逐位相同' % tag,
          np.array_equal(Bo['P'], Bn['P'], equal_nan=True) and Bo['ric'] == Bn['ric'])
    check('T0b %s 新旧代码训练后 CPU / numpy 随机数状态相同' % tag,
          torch.equal(Bo['r_end'], Bn['r_end']) and np_state_equal(Bo['n_end'], Bn['n_end']))

    A0 = train(BaselineModel, arch, d, extra_ffn=True, shared_init=True, gate_init=0.0)
    dA = maxdiff(A0['W'], Bn['W'], keys)
    check('T2 %s 对齐、门控固定 0：%d 轮后主干权重与基线逐位相同' % (tag, EPOCHS), dA == 0.0,
          '最大差 %.2e（%d 个张量），%.0f 秒' % (dA, len(keys), A0['sec']))
    check('T2 %s 对齐、门控固定 0：测试集预测与 RankIC 与基线逐位相同' % tag,
          np.array_equal(A0['P'], Bn['P'], equal_nan=True) and A0['ric'] == Bn['ric'], 'RankIC %.10f' % A0['ric'])
    check('T2 %s 对齐：建完后与训练后的 CPU / numpy 随机数状态都与基线相同' % tag,
          torch.equal(A0['s1'], Bn['s1']) and torch.equal(A0['r_end'], Bn['r_end']) and np_state_equal(A0['n_end'], Bn['n_end']))
    check('T2 %s 对齐：门控保持 0' % tag, A0['gate'] == 0.0, str(A0['gate']))
    # 附录 A「No reuse」：训练期间从 CPU 流取的数（DataLoader 每次迭代取一个种子，num_workers=0 时不用）
    # 落在 [S1, S1+k)；扩展网络从 S1 建主干时用掉的那一段长 b = 基线建网络用的数 − 输出层的 129 个，随后被基线覆盖。
    torch.manual_seed(SEED); s0 = torch.get_rng_state()
    n_base = gap32(s0, Bn['s1'], 2_000_000)
    k = gap32(Bn['s1'], Bn['r_end'], 100_000)
    d_h = Bn['W']['head.fc.weight'].shape[1]
    b = None if n_base is None else n_base - (d_h + 1)
    say('  CPU 流：基线建网络用 %s 个 32 位数（主干 %s 个），fit（训练 %d 轮，每轮含一次验证）期间取 %s 个' % (n_base, b, EPOCHS, k))
    check('T2 %s 训练期间取的 CPU 随机数落在扩展网络主干那一段内（k < b）' % tag, k is not None and b is not None and k < b,
          'k=%s，b=%s' % (k, b))

    U0 = train(BaselineModel, arch, d, extra_ffn=True, gate_init=0.0)
    dU = maxdiff(U0['W'], Bn['W'], keys)
    nd = sum(1 for kk in keys if not torch.equal(U0['W'][kk], Bn['W'][kk]))
    check('T3 %s 不对齐、门控固定 0：训练后与基线不同' % tag, dU > 0 and not np.array_equal(U0['P'], Bn['P'], equal_nan=True),
          '最大差 %.2e，%d/%d 个张量不同；RankIC %.10f（差 %+.2e）' % (dU, nd, len(keys), U0['ric'], U0['ric'] - Bn['ric']))
    if tag != 'gru158':
        A1 = train(BaselineModel, arch, d, extra_ffn=True, shared_init=True, gate_init=0.1)
        d1 = maxdiff(A1['W'], Bn['W'], keys)
        # 2026-10-12 审查修正：门控是 float32，初值 0.1 读回是 0.10000000149011612，与 Python 的 0.1 永远不等，
        # 原来的 `!= 0.1` 恒为真；改为与 float32 的 0.1 比较，门控真的动过才算通过。
        check('T3 %s 对齐、门控 0.1 可训练：训练后与基线不同（分支起作用）' % tag,
              d1 > 0 and A1['gate'] != float(np.float32(0.1)),
              '最大差 %.2e；门控 0.1 -> %.6f；RankIC %.10f（差 %+.2e）' % (d1, A1['gate'], A1['ric'], A1['ric'] - Bn['ric']))
        # T4（2026-10-12 审查补充）：设计前提「GRU 主干没有 dropout，分支占用全局 CUDA 流不影响主干」的直接检验。
        # 对齐初值、但分支 dropout 改回全局流，门控固定 0：GRU 上必须与基线逐位相同（不对齐在 GRU 上只剩初值一条途径）；
        # Transformer 上必须不同（主干 dropout 掩码被分支错开，初值与 dropout 两条途径都在）。
        I0 = train(BaselineModel, arch, d, private=False, extra_ffn=True, shared_init=True, gate_init=0.0)
        ni = sum(1 for kk in keys if not torch.equal(I0['W'][kk], Bn['W'][kk]))
        same = ni == 0 and np.array_equal(I0['P'], Bn['P'], equal_nan=True) and I0['ric'] == Bn['ric']
        check('T4 %s 对齐初值、分支 dropout 用全局 CUDA 流、门控固定 0：%s' % (tag, '与基线逐位相同' if arch == 'gru' else '与基线不同'),
              same == (arch == 'gru'), '%d/%d 个张量不同；RankIC %.10f（基线 %.10f）' % (ni, len(keys), I0['ric'], Bn['ric']))
        del I0
    del Bo, Bn, A0, U0

say('结果：%s' % ('全部通过' if not FAIL else '不通过 %s' % FAIL))
LOG.close()
sys.exit(1 if FAIL else 0)
