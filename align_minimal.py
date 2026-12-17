# -*- coding: utf-8 -*-
"""
align_minimal.py —— 对齐构造的最小可运行示例（2026-10-12）
Minimal, self-contained demonstration of the alignment construction (2026-10-12)

只依赖 torch 与 numpy，不导入本项目的任何模块，CPU 上一分钟左右跑完。
Needs only torch and numpy (no project imports); runs on a CPU in about a minute.

    python align_minimal.py                         # 默认 16 个种子、8 轮 / default: 16 seeds, 8 epochs
    python align_minimal.py --seeds 8 --epochs 4    # 更快 / faster

任何一项检验不通过都会抛出 AssertionError；全部通过时最后一行打印 ALL CHECKS PASSED。
Every check is an assert; the last line reads ALL CHECKS PASSED only if all of them hold.

------------------------------------------------------------------------------------------
玩具模型与数据 / Toy model and data
------------------------------------------------------------------------------------------
基线 B（对应原版 MASTER）：x -> enc(Linear 16->32) -> ReLU -> dropout -> dec(Linear 32->1) -> 预测。
扩展 E（对应 MASTER + 纯容量分支 ExtraFFN）：在骨干 dropout 与 dec 之间插入门控分支
    z <- z + gate * fc2(dropout(ReLU(fc1(z))))，fc1: 32->8，fc2: 8->32，分支有自己的 dropout。
分支在 dec 之前构造，与 master.py 中 ExtraFFN 插在解码层之前相同，所以常规构造时 dec 的初值会变。
数据是合成的“日 x 股票”截面（40 只股票，150 个训练日，100 个测试日），用本地 RandomState 生成，
不碰全局随机数。每天一个 batch，天的顺序由 numpy 全局流打乱；MSE 损失、clip_grad_value_(3.0)、Adam，
与 base_model.SequenceModel.train_epoch 相同。结果指标是测试日的平均日度 RankIC。

Baseline B (stands for MASTER): x -> enc (Linear 16->32) -> ReLU -> dropout -> dec (Linear 32->1).
Extension E (stands for MASTER + the capacity branch ExtraFFN): a gated branch
z <- z + gate * fc2(dropout(ReLU(fc1(z)))) (fc1 32->8, fc2 8->32) with its own dropout, inserted between the
backbone dropout and dec and constructed before dec, as ExtraFFN sits before MASTER's decoder.
Synthetic day x stock cross-sections (40 stocks, 150 training days, 100 test days) come from a
local RandomState. One day per batch, day order shuffled by the global numpy stream, MSE loss,
clip_grad_value_(3.0), Adam, as in base_model.SequenceModel.train_epoch. Result = mean daily
rank IC over the test days.

------------------------------------------------------------------------------------------
第 1 部分 PLAIN（常规构造）/ Part 1, PLAIN (the usual construction)
------------------------------------------------------------------------------------------
同一种子 s 下按常规方式建 E。分支在 dec 之前构造，消耗了全局 CPU 流，dec 的初值因此与 B 不同；
分支的 dropout 也从全局流取掩码，此后骨干 dropout 的掩码全部错位。脚本打印初值不同的骨干张量个数、
骨干 dropout 掩码相同的训练步数，并示范：即使把门控冻结在 0（分支对输出毫无贡献），训练后的骨干权重、
预测和 RankIC 也与 B 不同——这部分差异全部来自随机数错位，与分支本身无关。PLAIN 同时改了两样东西
（dec 的初值与骨干掩码流），所以不能当作“只共享初值”的对照。
With the same seed, E built the usual way draws its branch's initial values from the global CPU
stream before dec, so dec starts from different values; the branch's dropout draws from the global
stream too, so every later backbone dropout mask is shifted. The script prints how many backbone
tensors start differently and on how many training steps the backbone masks agree, and shows that
even with the gate frozen at zero (the branch contributes nothing) the trained backbone, the
predictions and the rank IC differ from B: that difference is pure random-number misalignment.
PLAIN changes two things at once (dec's initial values and the backbone mask stream), so it is not a
clean "shared initial values only" arm.

------------------------------------------------------------------------------------------
第 2 部分 ALIGNED（附录 A 的设备无关版本）/ Part 2, ALIGNED (device-independent, Appendix A)
------------------------------------------------------------------------------------------
build_aligned(s) 按 paper/sec_appendix.tex 附录 A 的步骤：
  1. 用 s 设 numpy（数据顺序）与 torch CPU 生成器（初值；CPU 上也包括 dropout 掩码）；
  2. 建基线 B，其初始化消耗 CPU 流的一段 [S0, S1)；
  3. 记下 S1，再建 E；分支的初值取自私有生成器（种子 s + 2*7919），不取自全局流；
  4. 把 B 的张量拷进 E 的骨干，并断言 E 有而 B 没有的参数恰好是分支的参数；
  5. 把全局 CPU 生成器恢复到 S1；
  6. 分支的 dropout 改用私有生成器，种子 s + 7919，大于任何全局种子，因而与任何一次运行的全局流都不重合。
随后：
  2a. 门控冻结在 0：B 与 E 训练若干轮后，骨干权重与测试预测逐位相同（torch.equal），每一步的骨干
      dropout 掩码相同，训练开始时的全局 torch / numpy 随机数状态相同。
  2b. 门控可训练（初值 0.1，与 master.py 相同）：E 的骨干仍以 B 的初值和 B 的 dropout 掩码起步，
      两臂的逐种子结果紧密耦合——配对差的标准差远小于 PLAIN 的配对差标准差。
build_aligned(s) follows the steps of Appendix A (paper/sec_appendix.tex): seed numpy (data order)
and the torch CPU generator with s; build B, which consumes a segment [S0, S1) of the CPU stream;
record S1 and build E with the branch initialised from a PRIVATE generator (seed s + 2*7919);
copy B's tensors into E's backbone and assert that the keys E has and B lacks are exactly the
branch's; restore the global CPU generator to S1; give the branch's dropout a private generator
seeded s + 7919, larger than any global seed, so it cannot coincide with the global stream of any run.
2a. Gate frozen at zero: after training, backbone weights and test predictions of B and E are
    bitwise identical, every backbone dropout mask agrees, and the global torch/numpy states at the
    start of training are equal.
2b. Trainable gate (initial value 0.1, as in master.py): E's backbone still starts from B's values
    and draws B's dropout masks, and the per-seed results of the two arms are tightly coupled: the
    SD of the paired differences is far smaller than without alignment.

结果耦合是经验性质，不由构造保证：初值与掩码逐位一致在任何设置下都成立（2a、2b 的断言），但可训练的门控
使两臂的轨迹逐渐分开，分开的快慢取决于分支相对骨干的大小和训练长度。本机（torch 2.9.1，CPU，种子 0-15）
上配对差 SD 之比（对齐 / PLAIN）：分支宽 8（默认）时 4、8、20 轮为 0.171、0.133、0.281；分支宽 32 时为
0.467、0.295、0.618。2b 的判据（比值 < 0.5）按默认设置定；改大 BRANCH_HID 或 --epochs 时它可能不成立，
那说明耦合变弱，不说明构造出错。
The coupling of results is empirical, not guaranteed by the construction. The bitwise agreement of
initial values and masks holds in every setting (asserted in 2a and 2b), but a trainable gate lets
the two trajectories drift apart, faster for a larger branch relative to the backbone and for longer
training. Here (torch 2.9.1, CPU, seeds 0-15) the paired-difference SD ratio aligned/plain was
0.171, 0.133, 0.281 at 4, 8, 20 epochs with branch width 8 (the default) and 0.467, 0.295, 0.618
with width 32. The criterion of 2b (ratio < 0.5) is set for the defaults; with a larger BRANCH_HID
or more epochs it may fail, which signals weaker coupling, not a broken construction.

------------------------------------------------------------------------------------------
为什么用“设备无关”版本 / Why the device-independent version
------------------------------------------------------------------------------------------
master.py 的 shared_init 在第 3 步让分支的初值取自 S1 之后的全局 CPU 流。在 GPU 上这没有问题：
恢复到 S1 后，CPU 流只再给出 DataLoader 的种子，骨干 dropout 用的是 CUDA 生成器。本脚本在 CPU 上训练，
骨干 dropout 会从恢复后的 S1 起取数，很快就会用到分支初值用过的那段随机数（随机数复用），
所以这里让分支的初值也走私有生成器。这样 E 的骨干在建造时从全局流取的数随后被 B 的张量覆盖、
不再使用，分支初值与任何掩码都来自不同的流。注意：这个版本与 master.py 不逐位相同，本项目所有
对齐运行都在 GPU 上用 master.py 的版本训练。
master.py (shared_init) draws the branch's initial values from the global CPU stream after S1. That
is safe on a GPU, where after the restore the CPU stream only yields the data-loader seeds and the
backbone dropout draws from the CUDA generator. On a CPU the backbone dropout would draw from the
restored stream and soon reach the numbers used for the branch's initial values, so this script also
gives the branch's initialisation a private generator. It is therefore not bit-for-bit the code
path of master.py; all aligned runs in the paper were trained on GPUs with master.py's version.

------------------------------------------------------------------------------------------
与本项目代码的对应 / Mapping onto this project
------------------------------------------------------------------------------------------
  seed_all(s)             <-> base_model.SequenceModel.__init__：np.random.seed / torch.manual_seed /
                              torch.cuda.manual_seed_all
  Baseline / Extension    <-> MASTERModel._build(False, extra_ffn=False, ...) / _build(use_graph)
  build_aligned           <-> MASTERModel.init_model 的 shared_init 分支（master.py）：
                              base = _build(...); after = torch.get_rng_state(); self.model = _build(...);
                              load_state_dict(strict=False) 并断言 missing 只含分支键；
                              torch.set_rng_state(after); gen_seed = seed + 7919（_private_branch_dropout）。
                              master.py 的 ExtraFFN 是 layers.5、解码层由 layers.5 移到 layers.6，
                              拷贝前要改键名（init_model 里 layers.5 -> layers.6 的改名）；玩具模型用具名子模块，不需要改名。
  GenDropout(gen_seed)    <-> GraphAttention / ExtraFFN 的私有生成器 dropout（master.py 的 GraphAttention.forward / ExtraFFN.forward：
                              bernoulli_(1-p, generator=...)，x * keep / (1-p)）
  train_and_test          <-> base_model.SequenceModel.train_epoch（逐日 batch、numpy 打乱、MSE、
                              clip_grad_value_(3.0)、Adam）
  第 2a 部分               <-> 附录 A “What the tests check”（台账 #48：本地 RTX 5060 Ti、CSI300、种子 0、
                              25 轮，30 个骨干张量与测试预测逐位相同）
玩具结果只用于演示构造本身，不是关于 MASTER 的证据，不进入论文数字。
The toy numbers only illustrate the construction; they are not evidence about MASTER and are not
paper numbers.
"""
import argparse
import math
import platform
import sys
import time

import numpy as np
import torch
import torch.nn as nn

# ---------------------------------------------------------------------------------------
# 常量 / constants
# ---------------------------------------------------------------------------------------
DROP_OFFSET = 7919        # 分支 dropout 私有生成器种子 = s + 7919（与 master.py 的 MASTERModel._private_branch_dropout 相同；2026-10-13 行号改函数名）
INIT_OFFSET = 2 * 7919    # 分支初值私有生成器种子 = s + 15838（设备无关版本新增）；
                          # 对 0 <= s < 7919，{s}、{s+7919}、{s+15838} 三组种子两两不相交
D_IN, HID, P_DROP = 16, 32, 0.3
BRANCH_HID = 8            # 分支隐层宽度（瓶颈）；master.py 的 ExtraFFN 是 d_model -> d_model -> d_model。
                          # 玩具骨干很小，宽 8 的分支参数量已与骨干相当；宽 32 时结果耦合明显变弱，见文件头说明
N_STOCK, N_TRAIN_DAYS, N_TEST_DAYS = 40, 150, 100
NOISE = 4.0               # 标签噪声：低信噪比，使种子噪声与股票排序中的量级相仿
LR, CLIP = 1e-3, 3.0
GATE_INIT = 0.1           # 与 master.py 的 gate_init 默认值相同
DATA_SEED = 20261012      # 合成数据只用本地 RandomState，不碰全局随机数
SD_RATIO_MAX = 0.5        # 2b 的判据：对齐配对差 SD 必须小于 PLAIN 配对差 SD 的一半


def seed_all(s):
    """对应 base_model.SequenceModel.__init__ 的设种子（CPU 上没有 CUDA 流）。"""
    np.random.seed(s)
    torch.manual_seed(s)


# ---------------------------------------------------------------------------------------
# 数据 / data
# ---------------------------------------------------------------------------------------
def make_data():
    rng = np.random.RandomState(DATA_SEED)
    n_days = N_TRAIN_DAYS + N_TEST_DAYS
    X = rng.randn(n_days, N_STOCK, D_IN).astype(np.float32)
    W = rng.randn(D_IN, 4) / math.sqrt(D_IN)
    a = rng.randn(4)
    signal = np.tanh(X @ W) @ a + 0.5 * X[..., 0] * X[..., 1]
    y = signal + NOISE * rng.randn(n_days, N_STOCK)
    y = (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True)   # 每日截面 z-score（对应 base_model 的 zscore）
    y = y.astype(np.float32)
    n = N_TRAIN_DAYS
    return (torch.from_numpy(X[:n]), torch.from_numpy(y[:n]),
            torch.from_numpy(X[n:]), y[n:])


def mean_rank_ic(pred, y):
    """测试日平均日度 RankIC（每天预测与标签的 Spearman 相关，再对天取均值）。"""
    def rank(m):
        return m.argsort(1).argsort(1).astype(np.float64)
    rp, ry = rank(pred), rank(y)
    rp -= rp.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    ic = (rp * ry).sum(1) / np.sqrt((rp ** 2).sum(1) * (ry ** 2).sum(1))
    return float(ic.mean())


# ---------------------------------------------------------------------------------------
# 模型 / models
# ---------------------------------------------------------------------------------------
class GenDropout(nn.Module):
    """dropout，掩码显式生成。gen_seed 为 None 时掩码取自全局 CPU 流（与 nn.Dropout 同一来源，即常规做法）；
    否则取自私有生成器（对应 master.py 第 64-68、97-101 行）。record 为列表时记下每一步的掩码，只为演示。"""

    def __init__(self, p):
        super().__init__()
        self.p = float(p)
        self.gen_seed = None
        self._gen = None
        self.record = None

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        gen = None
        if self.gen_seed is not None:
            if self._gen is None:
                self._gen = torch.Generator(device=x.device)
                self._gen.manual_seed(int(self.gen_seed))
            gen = self._gen
        keep = torch.empty_like(x).bernoulli_(1.0 - self.p, generator=gen)
        if self.record is not None:
            self.record.append(keep)
        return x * keep / (1.0 - self.p)


def _linear(d_in, d_out, gen=None):
    """gen 为 None：常规 nn.Linear，初值取自全局 CPU 流。
    否则跳过默认初始化（skip_init 不消耗随机数），用私有生成器按 nn.Linear 默认初始化的同一分布
    U(-1/sqrt(fan_in), 1/sqrt(fan_in)) 赋初值（kaiming_uniform_(a=sqrt(5)) 的界恰为 1/sqrt(fan_in)），
    所以分支初值的分布与常规构造相同，只是来源换成私有流。"""
    if gen is None:
        return nn.Linear(d_in, d_out)
    lin = torch.nn.utils.skip_init(nn.Linear, d_in, d_out)
    bound = 1.0 / math.sqrt(d_in)
    with torch.no_grad():
        lin.weight.uniform_(-bound, bound, generator=gen)
        lin.bias.uniform_(-bound, bound, generator=gen)
    return lin


class Baseline(nn.Module):
    """基线 B：enc -> ReLU -> dropout -> dec。"""

    def __init__(self):
        super().__init__()
        self.enc = nn.Linear(D_IN, HID)
        self.drop = GenDropout(P_DROP)
        self.dec = nn.Linear(HID, 1)

    def forward(self, x):
        z = self.drop(torch.relu(self.enc(x)))
        return self.dec(z).squeeze(-1)


class Branch(nn.Module):
    """门控分支（对应 master.py 的 ExtraFFN，去掉 LayerNorm）：z + gate * fc2(dropout(ReLU(fc1(z))))。"""

    def __init__(self, gate_init, init_gen=None):
        super().__init__()
        self.fc1 = _linear(HID, BRANCH_HID, init_gen)
        self.drop = GenDropout(P_DROP)
        self.fc2 = _linear(BRANCH_HID, HID, init_gen)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, z):
        return z + self.gate * self.fc2(self.drop(torch.relu(self.fc1(z))))


class Extension(nn.Module):
    """扩展 E：骨干与 B 同名（enc、drop、dec），分支在 dec 之前构造并插入。"""

    def __init__(self, gate_init, init_gen=None):
        super().__init__()
        self.enc = nn.Linear(D_IN, HID)
        self.drop = GenDropout(P_DROP)
        self.branch = Branch(gate_init, init_gen)
        self.dec = nn.Linear(HID, 1)

    def forward(self, x):
        z = self.drop(torch.relu(self.enc(x)))
        z = self.branch(z)
        return self.dec(z).squeeze(-1)


# ---------------------------------------------------------------------------------------
# 对齐构造（附录 A，设备无关版本）/ the alignment construction (Appendix A, device-independent)
# ---------------------------------------------------------------------------------------
def build_aligned(s, gate_init):
    # 种子必须小于偏移量，私有种子才不会与任何全局种子重合
    assert 0 <= s < DROP_OFFSET, 'seed must be below the offset so private seeds never equal a global seed'
    seed_all(s)                                            # 步骤 1
    base = Baseline()                                      # 步骤 2：消耗 [S0, S1)
    S1 = torch.get_rng_state().clone()                     # 步骤 3：记下 S1
    g_init = torch.Generator()
    g_init.manual_seed(s + INIT_OFFSET)
    ext = Extension(gate_init, init_gen=g_init)            # 骨干取 S1 之后的全局流（随后被覆盖），分支取私有流
    sd = base.state_dict()
    missing, unexpected = ext.load_state_dict(sd, strict=False)   # 步骤 4
    branch_keys = {'branch.' + k for k in ext.branch.state_dict()}
    assert not unexpected, unexpected
    assert set(missing) == branch_keys, (missing, branch_keys)
    assert set(ext.state_dict()) - set(sd) == branch_keys
    for k, v in sd.items():
        assert torch.equal(ext.state_dict()[k], v), k
    # 分支初值只取决于私有种子：用同一私有种子重建分支，必须逐位相同（构造不消耗全局流）
    g_chk = torch.Generator()
    g_chk.manual_seed(s + INIT_OFFSET)
    ref = Branch(gate_init, init_gen=g_chk)
    for k, v in ref.state_dict().items():
        assert torch.equal(ext.branch.state_dict()[k], v), k
    torch.set_rng_state(S1)                                # 步骤 5
    ext.branch.drop.gen_seed = s + DROP_OFFSET             # 步骤 6
    del base, ref
    return ext


# ---------------------------------------------------------------------------------------
# 训练与评估 / training and evaluation
# ---------------------------------------------------------------------------------------
def train_and_test(model, data, epochs, record_masks):
    Xtr, Ytr, Xte, _ = data
    if record_masks:
        model.drop.record = []
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    n_days = Xtr.shape[0]
    for _ in range(epochs):
        model.train()
        order = np.arange(n_days)
        np.random.shuffle(order)                 # 数据顺序：numpy 全局流（对应 DailyBatchSamplerRandom）
        for d in order:
            d = int(d)
            pred = model(Xtr[d])
            loss = ((pred - Ytr[d]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_value_(model.parameters(), CLIP)
            opt.step()
    model.eval()
    with torch.no_grad():
        preds = model(Xte)
    masks = model.drop.record
    model.drop.record = None
    return preds, masks


def run(arm, s, data, epochs, gate_init=GATE_INIT, freeze_gate=False, record_masks=False):
    """arm: 'B' 基线；'plain' 常规构造的 E；'aligned' 对齐构造的 E。"""
    if arm == 'B':
        seed_all(s)
        model = Baseline()
    elif arm == 'plain':
        seed_all(s)
        model = Extension(gate_init)
    elif arm == 'aligned':
        model = build_aligned(s, gate_init)
    else:
        raise ValueError(arm)
    if freeze_gate:
        model.branch.gate.requires_grad_(False)
    init = {k: v.detach().clone() for k, v in model.state_dict().items()}
    torch_start = torch.get_rng_state().clone()
    np_start = np.random.get_state()[1].copy()
    preds, masks = train_and_test(model, data, epochs, record_masks)
    final = {k: v.detach().clone() for k, v in model.state_dict().items()}
    return dict(init=init, final=final, torch_start=torch_start, np_start=np_start,
                preds=preds, ic=mean_rank_ic(preds.numpy(), data[3]), masks=masks)


def n_same_masks(ma, mb):
    assert len(ma) == len(mb)
    return sum(bool(torch.equal(a, b)) for a, b in zip(ma, mb))


def backbone_diff(rb, re, which):
    """B 的每个张量在 E 中同名张量处是否逐位相同；返回不同的键列表。"""
    return [k for k in rb[which] if not torch.equal(rb[which][k], re[which][k])]


def paired_stats(a, b):
    d = np.asarray(b) - np.asarray(a)
    return dict(mean=float(d.mean()), sd=float(d.std(ddof=1)),
                corr=float(np.corrcoef(a, b)[0, 1]), pos=int((d > 0).sum()), n=len(d))


# ---------------------------------------------------------------------------------------
# 主程序 / main
# ---------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description='Minimal alignment example (CPU, torch + numpy).')
    ap.add_argument('--seeds', type=int, default=16, help='number of seeds 0..n-1 for the coupling comparison')
    ap.add_argument('--epochs', type=int, default=8)
    ap.add_argument('--frozen-seeds', type=int, default=3, help='seeds 0..n-1 for the bitwise frozen-gate test')
    args = ap.parse_args()
    assert 2 < args.seeds <= DROP_OFFSET and 1 <= args.frozen_seeds <= args.seeds and args.epochs >= 1

    torch.set_num_threads(1)     # 单线程：小张量更快，跨机器更易复现；两臂在同一进程里，逐位检验不依赖此设置
    t0 = time.time()
    print('align_minimal.py | python %s | torch %s | numpy %s | %s | threads %d' % (
        platform.python_version(), torch.__version__, np.__version__, platform.machine(), torch.get_num_threads()))
    print('toy: %d stocks x %d train days / %d test days, %d features, hidden %d, branch width %d, '
          'dropout %.1f, %d epochs, seeds 0..%d' % (N_STOCK, N_TRAIN_DAYS, N_TEST_DAYS, D_IN, HID, BRANCH_HID,
                                                    P_DROP, args.epochs, args.seeds - 1))
    data = make_data()
    seeds = list(range(args.seeds))
    steps = args.epochs * N_TRAIN_DAYS

    # 基线：每个种子一次（种子 0 记录骨干 dropout 掩码）
    B = {s: run('B', s, data, args.epochs, record_masks=(s == 0)) for s in seeds}
    keys = list(B[0]['init'])

    # ------------------------------------------------------------------ 第 1 部分 PLAIN
    print('\n[1] PLAIN: extension built the usual way with the same seed')
    P = {s: run('plain', s, data, args.epochs, record_masks=(s == 0)) for s in seeds}
    d_init = backbone_diff(B[0], P[0], 'init')
    same = n_same_masks(B[0]['masks'], P[0]['masks'])
    print('  seed 0: backbone tensors with different initial values: %d/%d (%s)' % (
        len(d_init), len(keys), ', '.join(d_init)))
    print('  seed 0: training steps with identical backbone dropout mask: %d/%d' % (same, steps))
    assert len(d_init) > 0, 'expected PLAIN backbone initial values to differ from the baseline'
    assert same < steps, 'expected PLAIN backbone dropout masks to be shifted against the baseline'

    Pz = run('plain', 0, data, args.epochs, gate_init=0.0, freeze_gate=True)
    d_fin = backbone_diff(B[0], Pz, 'final')
    max_dp = float((B[0]['preds'] - Pz['preds']).abs().max())
    print('  seed 0, gate frozen at 0 (branch adds nothing): trained backbone tensors differing: %d/%d, '
          'max |pred diff| %.3g, rank IC %.5f vs baseline %.5f' % (
              len(d_fin), len(keys), max_dp, Pz['ic'], B[0]['ic']))
    # 门控为 0 时 PLAIN 仍应与基线不同（差异只来自随机数错位）
    assert len(d_fin) > 0 and max_dp > 0, 'expected PLAIN with a zero gate to still differ from the baseline'

    # ------------------------------------------------------------------ 第 2a 部分 ALIGNED，门控冻结
    print('\n[2a] ALIGNED, gate frozen at 0: bitwise test')
    for s in range(args.frozen_seeds):
        A = run('aligned', s, data, args.epochs, gate_init=0.0, freeze_gate=True, record_masks=(s == 0))
        assert torch.equal(A['torch_start'], B[s]['torch_start']), 'global torch state differs at the start of training'
        assert np.array_equal(A['np_start'], B[s]['np_start']), 'numpy state differs at the start of training (data order)'
        d_i = backbone_diff(B[s], A, 'init')
        d_f = backbone_diff(B[s], A, 'final')
        pred_eq = bool(torch.equal(A['preds'], B[s]['preds']))
        msg = '  seed %d: initial backbone identical %d/%d, trained backbone identical %d/%d, ' \
              'test predictions bitwise identical: %s' % (s, len(keys) - len(d_i), len(keys),
                                                          len(keys) - len(d_f), len(keys), pred_eq)
        if s == 0:
            ms = n_same_masks(B[0]['masks'], A['masks'])
            msg += ', identical backbone dropout masks %d/%d' % (ms, steps)
            assert ms == steps, 'aligned backbone dropout masks differ from the baseline'
        print(msg)
        assert not d_i and not d_f and pred_eq, (d_i, d_f, pred_eq)

    # ------------------------------------------------------------------ 第 2b 部分 ALIGNED，门控可训练
    print('\n[2b] ALIGNED, trainable gate (initial %.1f): coupling of per-seed results' % GATE_INIT)
    A = {s: run('aligned', s, data, args.epochs, record_masks=(s == 0)) for s in seeds}
    for s in seeds:
        assert torch.equal(A[s]['torch_start'], B[s]['torch_start'])
        assert np.array_equal(A[s]['np_start'], B[s]['np_start'])
        assert not backbone_diff(B[s], A[s], 'init'), s
    ms = n_same_masks(B[0]['masks'], A[0]['masks'])
    print('  all seeds: initial backbone identical to the baseline; seed 0: identical backbone dropout '
          'masks %d/%d' % (ms, steps))
    # 门控可训练时骨干 dropout 掩码也应逐步相同（只取决于张量形状）
    assert ms == steps, 'aligned backbone dropout masks differ from the baseline (trainable gate)'

    ic_b = [B[s]['ic'] for s in seeds]
    ic_p = [P[s]['ic'] for s in seeds]
    ic_a = [A[s]['ic'] for s in seeds]
    print('  %4s  %9s  %9s  %9s  %9s  %9s' % ('seed', 'B', 'E plain', 'E aligned', 'd plain', 'd aligned'))
    for s, b, p, a in zip(seeds, ic_b, ic_p, ic_a):
        print('  %4d  %9.5f  %9.5f  %9.5f  %+9.5f  %+9.5f' % (s, b, p, a, p - b, a - b))
    print('  seed SD of rank IC: B %.5f, E plain %.5f, E aligned %.5f' % (
        np.std(ic_b, ddof=1), np.std(ic_p, ddof=1), np.std(ic_a, ddof=1)))
    sp, sa = paired_stats(ic_b, ic_p), paired_stats(ic_b, ic_a)
    for name, st in (('plain  ', sp), ('aligned', sa)):
        print('  %s: mean paired diff %+.5f, SD of paired diff %.5f, corr(B, E) across seeds %.3f, '
              'E > B in %d/%d seeds' % (name, st['mean'], st['sd'], st['corr'], st['pos'], st['n']))
    ratio = sa['sd'] / sp['sd']
    print('  SD ratio aligned/plain %.3f (seeds needed for the same SE of the mean difference: x%.3f)' % (
        ratio, ratio ** 2))
    assert ratio < SD_RATIO_MAX, ('coupling weaker than the criterion (SD ratio %.3f >= %.2f); the bitwise checks '
                                  'above passed, see the docstring on how coupling depends on branch size and '
                                  'training length' % (ratio, SD_RATIO_MAX))
    assert sa['corr'] > sp['corr'], 'aligned per-seed results are not more correlated with the baseline than plain'

    print('\nruntime %.1f s' % (time.time() - t0))
    print('ALL CHECKS PASSED')
    return 0


if __name__ == '__main__':
    sys.exit(main())
