import torch
from torch import nn
from torch.nn.modules.linear import Linear
from torch.nn.modules.dropout import Dropout
from torch.nn.modules.normalization import LayerNorm
import math

from base_model import SequenceModel


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.shape[1], :]


class GraphAttention(nn.Module):
    """
    在给定的关系图上做多头图注意力(GAT)。

    与 SAttention 的区别:SAttention 的边是学出来的(QK^T,全连接),
    这里的边由 adj 给定,注意力只在邻居之间分配 —— 这是 LSR-IGRU 一类工作
    使用关系图的方式,容量比"一个全局标量偏置"大几个数量级。

    输入 x [N, T, D],adj [N, N];输出 [N, T, D]。
    """

    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.nhead = nhead
        self.dim = d_model // nhead
        self.W = nn.Linear(d_model, self.dim * nhead, bias=False)
        # 标准 GAT 的 a^T[Wh_i || Wh_j] 拆成源/目标两半,
        # 避免构造 [N,N,2*dim] 的大张量
        self.a_src = nn.Parameter(torch.empty(nhead, self.dim))
        self.a_dst = nn.Parameter(torch.empty(nhead, self.dim))
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.leaky = nn.LeakyReLU(0.2)
        self.drop = nn.Dropout(dropout)
        # 共享初始化实验：gen_seed 不为 None 时，本分支的 dropout 改用独立生成器，
        # 不消耗全局随机数，使主干各层的 dropout 掩码与原版 MASTER 同种子时一致。None 时行为与原来逐位相同。
        self.gen_seed = None
        self._gen = None

    def forward(self, x, adj):
        N, T, _ = x.shape
        h = self.W(x).view(N, T, self.nhead, self.dim).permute(2, 1, 0, 3)   # [H,T,N,dim]
        es = (h * self.a_src.view(self.nhead, 1, 1, self.dim)).sum(-1)       # [H,T,N]
        ed = (h * self.a_dst.view(self.nhead, 1, 1, self.dim)).sum(-1)       # [H,T,N]
        e = self.leaky(es.unsqueeze(-1) + ed.unsqueeze(-2))                  # [H,T,N,N]
        # 加自环:否则没有同行的孤立点整行被 mask,softmax 会得到 NaN
        eye = torch.eye(N, device=adj.device, dtype=adj.dtype)
        e = e.masked_fill(~((adj + eye) > 0), float('-inf'))
        alpha = torch.softmax(e, dim=-1)
        if self.gen_seed is not None and self.training and self.drop.p > 0:
            if self._gen is None or self._gen.device != alpha.device:
                self._gen = torch.Generator(device=alpha.device); self._gen.manual_seed(int(self.gen_seed))
            keep = torch.empty_like(alpha).bernoulli_(1 - self.drop.p, generator=self._gen)
            alpha = alpha * keep / (1 - self.drop.p)
        else:
            alpha = self.drop(alpha)
        out = torch.matmul(alpha, h)                                          # [H,T,N,dim]
        return out.permute(2, 1, 0, 3).reshape(N, T, self.nhead * self.dim)


class ExtraFFN(nn.Module):
    """纯容量对照模块（2026-09-22）：与图分支结构上对称——并联一个前馈分支，由可学门控加权，
    但不引入任何外部信息，只是多一些参数。用来检验「对齐随机性」这一比较设计是否只对图有效，
    同时回答「单纯增加容量本身有没有用」。

    输出 x + gate * FFN(LayerNorm(x))；gate 初值与图分支一致（0.1）。
    gen_seed 不为 None 时，本分支的 dropout 使用独立生成器，不消耗全局随机数（共享初始化实验用）。
    """

    def __init__(self, d_model, dropout, gate_init=0.1):
        super().__init__()
        self.norm = LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        self.gen_seed = None
        self._gen = None

    def forward(self, x):
        h = self.act(self.fc1(self.norm(x)))
        if self.gen_seed is not None and self.training and self.drop.p > 0:
            if self._gen is None or self._gen.device != h.device:
                self._gen = torch.Generator(device=h.device); self._gen.manual_seed(int(self.gen_seed))
            keep = torch.empty_like(h).bernoulli_(1 - self.drop.p, generator=self._gen)
            h = h * keep / (1 - self.drop.p)
        else:
            h = self.drop(h)
        return x + self.gate * self.fc2(h)


class IndustryEmbed(nn.Module):
    """行业指示变量分支（2026-09-24，审稿意见：最便宜的行业信息注入方式）：
    给每只股票加一个按行业查表的向量，z = z + gate * E[industry]，加在特征投影之后、时间注意力之前，
    等价于把行业 one-hot 拼进输入特征再过一个线性层。不含 dropout，前向不消耗随机数；
    参数 (n_ind + 1) * d_model + 1，最后一行给查不到行业的股票。gate 初值与图分支一致（0.1）。
    与图分支的区别：只知道自己属于哪个行业，不知道同行业别的股票今天怎么样。"""

    def __init__(self, n_industries, d_model, gate_init=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_industries + 1, d_model)
        nn.init.normal_(self.emb.weight, std=d_model ** -0.5)   # 与线性投影后的特征同量级
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    def forward(self, z, ind):
        return z + self.gate * self.emb(ind).unsqueeze(1)


class SAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout, use_graph=False,
                 lam_init=0.0, lam_trainable=True, graph_mode='scalar',
                 gate_init=0.1):
        super().__init__()

        self.d_model = d_model
        self.nhead = nhead
        self.temperature = math.sqrt(self.d_model/nhead)

        # ---- 行业图偏置 ----
        # use_graph=False 时不创建 lam,state_dict 的键与原版完全一致,
        # 可以直接加载作者发布的预训练权重。
        self.use_graph = use_graph
        self.graph_mode = graph_mode
        if use_graph and graph_mode == 'gat':
            # GAT 分支与原注意力并联,由一个可学门控加权。
            # gate_init=0 时初始化输出与原版完全相同,但 GAT 内部参数的梯度
            # 要乘上 gate,于是第一步恒为 0 —— 在 lr=1e-5 下可能来不及启动。
            # 所以默认给一个小的非零值,让 GAT 从第一步就有梯度。
            self.gat = GraphAttention(d_model, nhead, dropout)
            self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        elif use_graph:
            # lam_init=0.0 且 lam_trainable=True 时与原实现完全等价。
            # 消融 B 用 lam_trainable=False 把 λ 冻住,检验"可学性"本身有没有价值。
            self.lam = nn.Parameter(torch.full((1,), float(lam_init)),
                                    requires_grad=bool(lam_trainable))

        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)

        attn_dropout_layer = []
        for i in range(nhead):
            attn_dropout_layer.append(Dropout(p=dropout))
        self.attn_dropout = nn.ModuleList(attn_dropout_layer)

        # input LayerNorm
        self.norm1 = LayerNorm(d_model, eps=1e-5)

        # FFN layerNorm
        self.norm2 = LayerNorm(d_model, eps=1e-5)
        self.ffn = nn.Sequential(
            Linear(d_model, d_model),
            nn.ReLU(),
            Dropout(p=dropout),
            Linear(d_model, d_model),
            Dropout(p=dropout)
        )

    def forward(self, x, adj=None):
        x = self.norm1(x)
        q = self.qtrans(x).transpose(0,1)
        k = self.ktrans(x).transpose(0,1)
        v = self.vtrans(x).transpose(0,1)

        if self.use_graph and adj is not None:
            # adj: [N, N],x 是 [N, T, D],注意力打分是 [T, N, N]
            assert adj.shape[0] == adj.shape[1] == x.shape[0], (
                f"adj 形状 {tuple(adj.shape)} 与股票数 N={x.shape[0]} 不匹配。"
                f"多半是 drop_extreme 之后没有同步过滤 adj。"
            )

        dim = int(self.d_model/self.nhead)
        att_output = []
        for i in range(self.nhead):
            if i==self.nhead-1:
                qh = q[:, :, i * dim:]
                kh = k[:, :, i * dim:]
                vh = v[:, :, i * dim:]
            else:
                qh = q[:, :, i * dim:(i + 1) * dim]
                kh = k[:, :, i * dim:(i + 1) * dim]
                vh = v[:, :, i * dim:(i + 1) * dim]

            scores = torch.matmul(qh, kh.transpose(1, 2)) / self.temperature  # [T, N, N]
            if self.use_graph and adj is not None and self.graph_mode == 'scalar':
                scores = scores + self.lam * adj.unsqueeze(0)                 # [1,N,N] 广播到 [T,N,N]
            atten_ave_matrixh = torch.softmax(scores, dim=-1)
            if self.attn_dropout:
                atten_ave_matrixh = self.attn_dropout[i](atten_ave_matrixh)
            att_output.append(torch.matmul(atten_ave_matrixh, vh).transpose(0, 1))
        att_output = torch.concat(att_output, dim=-1)

        if self.use_graph and adj is not None and self.graph_mode == 'gat':
            att_output = att_output + self.gate * self.gat(x, adj)

        # FFN
        xt = x + att_output
        xt = self.norm2(xt)
        att_output = xt + self.ffn(xt)

        return att_output


class TAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.qtrans = nn.Linear(d_model, d_model, bias=False)
        self.ktrans = nn.Linear(d_model, d_model, bias=False)
        self.vtrans = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = []
        if dropout > 0:
            for i in range(nhead):
                self.attn_dropout.append(Dropout(p=dropout))
            self.attn_dropout = nn.ModuleList(self.attn_dropout)

        # input LayerNorm
        self.norm1 = LayerNorm(d_model, eps=1e-5)
        # FFN layerNorm
        self.norm2 = LayerNorm(d_model, eps=1e-5)
        # FFN
        self.ffn = nn.Sequential(
            Linear(d_model, d_model),
            nn.ReLU(),
            Dropout(p=dropout),
            Linear(d_model, d_model),
            Dropout(p=dropout)
        )

    def forward(self, x):
        x = self.norm1(x)
        q = self.qtrans(x)
        k = self.ktrans(x)
        v = self.vtrans(x)

        dim = int(self.d_model / self.nhead)
        att_output = []
        for i in range(self.nhead):
            if i==self.nhead-1:
                qh = q[:, :, i * dim:]
                kh = k[:, :, i * dim:]
                vh = v[:, :, i * dim:]
            else:
                qh = q[:, :, i * dim:(i + 1) * dim]
                kh = k[:, :, i * dim:(i + 1) * dim]
                vh = v[:, :, i * dim:(i + 1) * dim]
            atten_ave_matrixh = torch.softmax(torch.matmul(qh, kh.transpose(1, 2)), dim=-1)
            if self.attn_dropout:
                atten_ave_matrixh = self.attn_dropout[i](atten_ave_matrixh)
            att_output.append(torch.matmul(atten_ave_matrixh, vh))
        att_output = torch.concat(att_output, dim=-1)

        # FFN
        xt = x + att_output
        xt = self.norm2(xt)
        att_output = xt + self.ffn(xt)

        return att_output


class Gate(nn.Module):
    def __init__(self, d_input, d_output,  beta=1.0):
        super().__init__()
        self.trans = nn.Linear(d_input, d_output)
        self.d_output =d_output
        self.t = beta

    def forward(self, gate_input):
        output = self.trans(gate_input)
        output = torch.softmax(output/self.t, dim=-1)
        return self.d_output*output


class TemporalAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.trans = nn.Linear(d_model, d_model, bias=False)

    def forward(self, z):
        h = self.trans(z) # [N, T, D]
        query = h[:, -1, :].unsqueeze(-1)
        lam = torch.matmul(h, query).squeeze(-1)  # [N, T, D] --> [N, T]
        lam = torch.softmax(lam, dim=1).unsqueeze(1)
        output = torch.matmul(lam, z).squeeze(1)  # [N, 1, T], [N, T, D] --> [N, 1, D]
        return output


class MASTER(nn.Module):
    def __init__(self, d_feat, d_model, t_nhead, s_nhead, T_dropout_rate, S_dropout_rate, gate_input_start_index, gate_input_end_index, beta, use_graph=False, lam_init=0.0, lam_trainable=True, graph_mode='scalar', gate_init=0.1, extra_ffn=False, industry_embed=False, n_industries=None):
        super(MASTER, self).__init__()
        # market
        self.gate_input_start_index = gate_input_start_index
        self.gate_input_end_index = gate_input_end_index
        self.d_gate_input = (gate_input_end_index - gate_input_start_index) # F'
        self.feature_gate = Gate(self.d_gate_input, d_feat, beta=beta)
        self.use_graph = use_graph
        # 行业指示变量分支放在 layers 之外，layers.* 的键名不变（与 extra_ffn 不同，无需重映射）
        self.ind_embed = IndustryEmbed(int(n_industries), d_model, gate_init=gate_init) if industry_embed else None

        # 原版这里是 nn.Sequential,但 Sequential 只能传一个参数,
        # adj 递不进 SAttention。换成 ModuleList 手动串起来。
        # ModuleList 和 Sequential 一样按下标命名子模块(layers.0 / layers.1 ...),
        # 所以 state_dict 的键名不变,原有权重仍可加载。
        self.layers = nn.ModuleList([
            # feature layer
            nn.Linear(d_feat, d_model),
            PositionalEncoding(d_model),
            # intra-stock aggregation
            TAttention(d_model=d_model, nhead=t_nhead, dropout=T_dropout_rate),
            # inter-stock aggregation
            SAttention(d_model=d_model, nhead=s_nhead, dropout=S_dropout_rate, use_graph=use_graph,
                       lam_init=lam_init, lam_trainable=lam_trainable, graph_mode=graph_mode,
                       gate_init=gate_init),
            TemporalAttention(d_model=d_model),
        ] + ([ExtraFFN(d_model=d_model, dropout=S_dropout_rate, gate_init=gate_init)] if extra_ffn else []) + [
            # decoder
            nn.Linear(d_model, 1)
        ])

    def forward(self, x, adj=None, ind=None):
        src = x[:, :, :self.gate_input_start_index] # N, T, D
        gate_input = x[:, -1, self.gate_input_start_index:self.gate_input_end_index]
        src = src * torch.unsqueeze(self.feature_gate(gate_input), dim=1)

        z = src
        for i, layer in enumerate(self.layers):
            # 只有 SAttention 需要 adj,其余层签名不变
            if isinstance(layer, SAttention):
                z = layer(z, adj)
            else:
                z = layer(z)
            if i == 0 and self.ind_embed is not None:
                assert ind is not None, 'industry_embed 模型需要每只股票的行业下标'
                z = self.ind_embed(z, ind)
        output = z.squeeze(-1)

        return output


class MASTERModel(SequenceModel):
    def __init__(
            self, d_feat, d_model, t_nhead, s_nhead, gate_input_start_index, gate_input_end_index,
            T_dropout_rate, S_dropout_rate, beta, use_graph=False,
            lam_init=0.0, lam_trainable=True, graph_mode='scalar', gate_init=0.1, shared_init=False, extra_ffn=False,
            industry_embed=False, industry_demean=False, align_mode=None, **kwargs,
    ):
        super(MASTERModel, self).__init__(**kwargs)
        self.d_model = d_model
        self.d_feat = d_feat

        self.gate_input_start_index = gate_input_start_index
        self.gate_input_end_index = gate_input_end_index

        self.T_dropout_rate = T_dropout_rate
        self.S_dropout_rate = S_dropout_rate
        self.t_nhead = t_nhead
        self.s_nhead = s_nhead
        self.beta = beta
        self.use_graph = use_graph
        self.lam_init = lam_init
        self.lam_trainable = lam_trainable
        self.graph_mode = graph_mode
        self.gate_init = gate_init
        # 拆分对齐（2026-10-12，实验 4：对齐的两部分各起多大作用）。align_mode 取值：
        #   None    ：由 shared_init 决定，False = 不对齐，True = 'full'；两者都与改动前逐位相同（默认）。
        #   'full'  ：即 shared_init=True。拷入基线初值、恢复 CPU 生成器、分支 dropout 用私有生成器。
        #   'init'  ：只对齐初值。拷入基线初值、恢复 CPU 生成器；分支 dropout 仍从全局 CUDA 流取数（与不对齐时相同），
        #             分支第一次前向之后，主干的 dropout 掩码与基线错开。
        #   'stream'：只对齐随机数流。按常规（不对齐）方式建模，主干初值与基线不同（与不对齐的扩展逐位相同）；
        #             分支 dropout 用私有生成器，主干 dropout 掩码沿用基线的 CUDA 流。
        # init / stream 只用于带 dropout 的分支（gat 图分支、纯容量分支）；行业指示分支没有 dropout，拆开没有意义。
        if align_mode is None:
            align_mode = 'full' if shared_init else None
        else:
            assert align_mode in ('full', 'init', 'stream'), 'align_mode 只能是 full / init / stream：%r' % (align_mode,)
            assert not shared_init or align_mode == 'full', 'shared_init=True 即 align_mode=full；只做一部分对齐时只给 align_mode'
            assert align_mode == 'full' or (use_graph and graph_mode == 'gat') or extra_ffn, \
                'align_mode=init / stream 只用于 gat 图分支或纯容量分支（两者各有自己的 dropout）'
        self.align_mode = align_mode
        self.shared_init = align_mode in ('full', 'init')   # 主干初值是否拷自同种子基线；align_mode=None 时即 bool(shared_init)
        self.extra_ffn = bool(extra_ffn)
        self.industry_embed = bool(industry_embed)
        self.industry_demean = bool(industry_demean)   # 行业内去均值输入（2026-09-29）：只改输入，网络与原版相同
        if self.industry_embed or self.industry_demean:
            assert self.industry_graph is not None, 'industry_embed / industry_demean 需要 industry_graph 提供行业下标'

        self.init_model()

    def _build(self, use_graph, extra_ffn=None, industry_embed=None):
        ie = self.industry_embed if industry_embed is None else industry_embed
        return MASTER(d_feat=self.d_feat, d_model=self.d_model, t_nhead=self.t_nhead, s_nhead=self.s_nhead,
                      T_dropout_rate=self.T_dropout_rate, S_dropout_rate=self.S_dropout_rate,
                      gate_input_start_index=self.gate_input_start_index,
                      gate_input_end_index=self.gate_input_end_index, beta=self.beta,
                      use_graph=use_graph,
                      lam_init=self.lam_init,
                      lam_trainable=self.lam_trainable,
                      graph_mode=self.graph_mode,
                      gate_init=self.gate_init,
                      extra_ffn=self.extra_ffn if extra_ffn is None else extra_ffn,
                      industry_embed=ie,
                      n_industries=self.industry_graph.n_industries if ie else None)

    def init_model(self):
        if not self.shared_init:
            self.model = self._build(self.use_graph)          # 原行为，逐位不变
            if self.align_mode == 'stream':
                # 只对齐随机数流（2026-10-12）：建模与不对齐时完全相同（不拷基线、不恢复 CPU 生成器），
                # 只把分支的 dropout 换到私有生成器上，使主干各层的 dropout 掩码沿用基线的 CUDA 流。
                n = self._private_branch_dropout()
                assert n > 0, 'align_mode=stream 需要带 dropout 的分支（GraphAttention / ExtraFFN）'
                print('align_mode=stream: 常规建模（主干初值与基线不同），%d 个分支的 dropout 改用私有生成器' % n, flush=True)
        else:
            # 共享初始化（2026-09-18）：与同种子的原版 MASTER 共享全部主干参数的初值、全局随机数状态与数据顺序。
            # 做法：先用当前随机数状态建一个原版 MASTER（与原版运行建出的完全相同），记下建完后的随机数状态；
            # 再建图模型（会多消耗随机数），把原版的参数拷进去，最后把随机数状态恢复到原版建完时的位置。
            # 图分支自己的参数（gat.*、gate）取自后续随机数；其 dropout 用独立生成器（种子 = seed + 7919；align_mode='init' 时不设）。
            assert (self.use_graph and self.graph_mode == 'gat') or self.extra_ffn or self.industry_embed, 'shared_init 只用于 gat 图模型、纯容量模块或行业指示分支'
            base = self._build(False, extra_ffn=False, industry_embed=False)   # 基线：不带任何新增模块
            after = torch.get_rng_state()
            self.model = self._build(self.use_graph)
            sd = base.state_dict()
            if self.extra_ffn:
                # 纯容量模块插在解码层之前，解码层下标由 5 变 6；拷贝前先把基线的解码层键名改过去，
                # 否则基线解码层会落空、新模型解码层拿不到基线初值。
                sd = {('layers.6.' + k.split('layers.5.')[1] if k.startswith('layers.5.') else k): v for k, v in sd.items()}
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            assert not unexpected, unexpected
            assert all('.gat.' in k or k.endswith('.gate') or k.startswith('layers.5.') or k.startswith('ind_embed.') for k in missing), missing
            torch.set_rng_state(after)
            if self.align_mode == 'full':
                self._private_branch_dropout()
            print('shared_init: 从同种子原版 MASTER 拷入 %d 个参数张量，图分支独有 %d 个' % (
                len(base.state_dict()), len(missing)), flush=True)
            if self.align_mode == 'init':
                # 只对齐初值（2026-10-12）：分支 dropout 不设私有生成器，照常从全局 CUDA 流取数
                print('align_mode=init: 主干初值拷自基线、CPU 生成器已恢复；分支 dropout 仍用全局 CUDA 流', flush=True)
            del base
        super(MASTERModel, self).init_model()

    def _private_branch_dropout(self):
        """分支（GraphAttention / ExtraFFN）的 dropout 改用独立生成器（种子 = seed + 7919），不消耗全局随机数；
        返回设置的分支个数（只带行业指示分支时为 0，与改动前相同）。align_mode='full'（即 shared_init）与 'stream' 用。"""
        n = 0
        for m in self.model.modules():
            if isinstance(m, (GraphAttention, ExtraFFN)):
                m.gen_seed = (0 if self.seed is None else int(self.seed)) + 7919
                n += 1
        return n

    def get_lam(self):
        """
        取出学到的图强度,用于监控和写论文。use_graph=False 时返回 None。
        scalar 模式返回 λ;gat 模式返回并联分支的门控值 —— 两者都是
        "模型给这张图分配了多大权重"的直接读数,含义可比。
        """
        for layer in self.model.layers:
            if isinstance(layer, SAttention) and layer.use_graph:
                if getattr(layer, 'graph_mode', 'scalar') == 'gat':
                    return float(layer.gate.detach().cpu().item())
                return float(layer.lam.detach().cpu().item())
        return None
