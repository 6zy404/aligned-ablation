"""
方差谱研究用的基线架构:LSTM / GRU / Transformer。

复用 base_model.SequenceModel 的训练循环、指标、种子控制与落盘逻辑,
只替换网络结构本身 —— 保证"架构"是唯一变量。

输入约定与 MASTER 一致:x 形状 [N, T, 221],
其中 0:158 是个股特征,158:221 是市场特征。
d_feat=158 时只取个股特征(符合文献惯例),
d_feat=221 时用全部(与 MASTER 输入完全一致)。

2026-10-12 新增(意见第 5 项:换一个主干检验对齐构造):
  BaselineModel 可选挂一个纯容量分支(extra_ffn=True),与 master.py 的 ExtraFFN 是同一个类:
  x + g * W2 ReLU(W1 LN(x)),门控初值 0.1,dropout 0.5,放在输出层之前(取最后一个时间步之后、fc 之前)。
  两种比较方式:
    shared_init=False  不对齐:直接按种子建带分支的网络(分支先于输出层建,故只有输出层初值与基线不同;
                       分支 dropout 用全局 CUDA 随机数流),与 MASTER 的 base_ffn 同法;
    shared_init=True   对齐:与 master.py MASTERModel.init_model 的 shared_init 完全同法 ——
                       先按种子建基线、记下 CPU 随机数状态、再建扩展网络,把基线的全部张量拷进主干,
                       断言「扩展有而基线没有」的键恰好是分支的键,恢复 CPU 随机数状态,
                       分支 dropout 改用私有生成器(种子 = seed + BRANCH_GEN_OFFSET,种子限定在 [0, 偏移) 内,
                       所以私有种子不可能等于任何一次运行的全局种子)。
  默认 extra_ffn=False / shared_init=False:不建分支,state_dict 键名、随机数消耗、前向计算与改动前逐位相同
  (test_backbone_ffn.py 的 T0 与改动前的 baselines.py.bak1012 逐位比较)。
"""
import math
import torch
from torch import nn

from base_model import SequenceModel
from master import ExtraFFN   # 2026-10-12:纯容量分支直接复用 MASTER 的同一个类,保证设计完全相同

# 2026-10-12:对齐时分支私有 dropout 生成器的种子偏移,与 master.py MASTERModel._private_branch_dropout(seed + 7919)相同。
# (原注释写的是「第 428 行」,master.py 同日被 item 4 改动后行号已移位,改为引用函数名。)
BRANCH_GEN_OFFSET = 7919


class _Head(nn.Module):
    """共用的收尾部分:取最后一个时间步 -> 线性输出一个分数。

    2026-10-12:ffn_dropout 不为 None 时,在取出的最后一个时间步之后、fc 之前插一个纯容量分支(ExtraFFN)。
    分支在 fc 之前建,与 MASTER 里 ExtraFFN 先于解码层建的顺序一致:不对齐时分支多消耗的随机数只改变 fc 的初值。
    ffn_dropout 为 None(默认)时不建分支,键名、参数初值与前向和原版完全相同。"""

    def __init__(self, d_hidden, ffn_dropout=None, gate_init=0.1):
        super().__init__()
        if ffn_dropout is not None:
            self.ffn = ExtraFFN(d_model=d_hidden, dropout=ffn_dropout, gate_init=gate_init)
        else:
            self.ffn = None
        self.fc = nn.Linear(d_hidden, 1)

    def forward(self, h):          # h: [N, T, H]
        z = h[:, -1, :]
        if self.ffn is not None:
            z = self.ffn(z)
        return self.fc(z).squeeze(-1)


class LSTMNet(nn.Module):
    def __init__(self, d_feat=158, d_hidden=128, num_layers=2, dropout=0.0, ffn_dropout=None, gate_init=0.1):
        super().__init__()
        self.d_feat = d_feat
        self.rnn = nn.LSTM(d_feat, d_hidden, num_layers=num_layers,
                           batch_first=True,
                           dropout=dropout if num_layers > 1 else 0.0)
        self.head = _Head(d_hidden, ffn_dropout=ffn_dropout, gate_init=gate_init)

    def forward(self, x, adj=None):
        h, _ = self.rnn(x[:, :, :self.d_feat])
        return self.head(h)


class GRUNet(nn.Module):
    def __init__(self, d_feat=158, d_hidden=128, num_layers=2, dropout=0.0, ffn_dropout=None, gate_init=0.1):
        super().__init__()
        self.d_feat = d_feat
        self.rnn = nn.GRU(d_feat, d_hidden, num_layers=num_layers,
                          batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.head = _Head(d_hidden, ffn_dropout=ffn_dropout, gate_init=gate_init)

    def forward(self, x, adj=None):
        h, _ = self.rnn(x[:, :, :self.d_feat])
        return self.head(h)


class _PE(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.shape[1], :]


class TransformerNet(nn.Module):
    """标准 Transformer 编码器,只在时间维做自注意力(不跨股票)。"""

    def __init__(self, d_feat=158, d_model=128, nhead=4, num_layers=2, dropout=0.1, ffn_dropout=None, gate_init=0.1):
        super().__init__()
        self.d_feat = d_feat
        self.proj = nn.Linear(d_feat, d_model)
        self.pe = _PE(d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=d_model * 4,
                                           dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = _Head(d_model, ffn_dropout=ffn_dropout, gate_init=gate_init)

    def forward(self, x, adj=None):
        h = self.pe(self.proj(x[:, :, :self.d_feat]))
        return self.head(self.enc(h))


NETS = {'lstm': LSTMNet, 'gru': GRUNet, 'transformer': TransformerNet}


class BaselineModel(SequenceModel):
    """把上面任一网络接进 SequenceModel 的训练/评测流程。

    2026-10-12 新增参数(默认值即原行为):
      extra_ffn    True 时在输出层之前挂纯容量分支(master.py ExtraFFN);
      shared_init  True 时按 MASTER 的对齐构造建网络(只用于 extra_ffn=True);
      gate_init    分支门控初值(默认 0.1,与 MASTER 相同;逐位检验时设 0 并冻结);
      ffn_dropout  分支的 dropout(默认 0.5,与 MASTER 的 ExtraFFN 相同,即 MASTER 的 S_dropout_rate)。"""

    def __init__(self, arch, d_feat=158, net_kwargs=None, extra_ffn=False, shared_init=False,
                 gate_init=0.1, ffn_dropout=0.5, **kwargs):
        if arch not in NETS:
            raise ValueError('arch 必须是 %s,收到 %r' % (list(NETS), arch))
        self.arch = arch
        self.d_feat = d_feat
        self.net_kwargs = dict(net_kwargs or {})
        self.extra_ffn = bool(extra_ffn)
        self.shared_init = bool(shared_init)
        self.gate_init = float(gate_init)
        self.ffn_dropout = float(ffn_dropout)
        assert not (self.shared_init and not self.extra_ffn), 'shared_init 只用于带纯容量分支的扩展(extra_ffn=True)'
        assert 'ffn_dropout' not in self.net_kwargs and 'gate_init' not in self.net_kwargs, \
            '分支参数请用 extra_ffn / gate_init / ffn_dropout 传,不要放进 net_kwargs'
        self.n_shared = None        # 对齐时从基线拷入的张量数(供日志与检验)
        self.branch_keys = None     # 扩展独有的键(分支)
        super(BaselineModel, self).__init__(**kwargs)
        self.init_model()

    def _build(self, extra_ffn):
        kw = dict(self.net_kwargs)
        if extra_ffn:
            kw.update(ffn_dropout=self.ffn_dropout, gate_init=self.gate_init)
        return NETS[self.arch](d_feat=self.d_feat, **kw)

    def init_model(self):
        if not self.shared_init:
            # 原行为(extra_ffn=False 时逐位不变);extra_ffn=True 即不对齐的扩展
            self.model = self._build(self.extra_ffn)
        else:
            # 对齐构造(2026-10-12),逐步照搬 master.py MASTERModel.init_model 的 shared_init 分支:
            # 1) 种子已在 SequenceModel.__init__ 里设好(numpy 数据顺序、CPU 初值、CUDA dropout);
            # 2) 用当前随机数状态建基线(与基线运行建出的完全相同),它消耗 CPU 流的一段 [S0, S1);
            # 3) 记下 S1,再从 S1 建扩展网络;分支参数取自 S1 之后的随机数,与 [S0, S1) 不相交;
            # 4) 把基线的全部张量拷进扩展的主干,断言扩展多出的键恰好是分支的键;
            # 5) 把 CPU 随机数状态恢复到 S1;
            # 6) 分支 dropout 用私有生成器(种子 seed + BRANCH_GEN_OFFSET),不消耗全局 CUDA 流;
            # 7) 之后照常训练(训练循环与基线相同)。
            assert self.seed is not None and 0 <= int(self.seed) < BRANCH_GEN_OFFSET, \
                '对齐要求种子在 [0, %d) 内,私有生成器的种子才不会与任何全局种子重合' % BRANCH_GEN_OFFSET
            base = self._build(False)                       # 基线:不带分支
            after = torch.get_rng_state()                   # S1
            self.model = self._build(True)
            sd = base.state_dict()
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            assert not unexpected, unexpected
            branch = sorted(k for k in self.model.state_dict() if k.startswith('head.ffn.'))
            assert branch and sorted(missing) == branch, (missing, branch)
            msd = self.model.state_dict()
            assert all(torch.equal(msd[k], v) for k, v in sd.items()), '拷贝后主干与基线不逐位相同'
            torch.set_rng_state(after)
            ffns = [m for m in self.model.modules() if isinstance(m, ExtraFFN)]
            assert len(ffns) == 1, len(ffns)
            ffns[0].gen_seed = int(self.seed) + BRANCH_GEN_OFFSET
            self.n_shared, self.branch_keys = len(sd), branch
            print('shared_init: 从同种子基线 %s 拷入 %d 个张量,分支独有 %d 个,分支 dropout 私有生成器种子 %d' % (
                self.arch, len(sd), len(branch), ffns[0].gen_seed), flush=True)
            del base
        super(BaselineModel, self).init_model()

    def get_lam(self):
        return None

    def get_gate(self):
        """2026-10-12:纯容量分支的门控值;没有分支时返回 None。"""
        head = getattr(self.model, 'head', None)
        if head is None or getattr(head, 'ffn', None) is None:
            return None
        return float(head.ffn.gate.detach().cpu().item())
