"""F 的前置检验：order_seed 把「数据顺序」与「初始化」两种随机性分开，且不传时行为不变。
依据：日期打乱只用 numpy 全局随机数（DailyBatchSamplerRandom.__iter__），网络初始化只用 torch。"""
import sys, tempfile
import numpy as np, pandas as pd, torch
sys.path.insert(0, '.')
from baselines import BaselineModel, GRUNet


class Mock:  # 与 test_regression.py 相同的造数方式
    def __init__(self, n_days=12, n_pool=60, T=8, F=159, seed=7):
        rng = np.random.RandomState(seed)
        dates = pd.date_range('2020-01-01', periods=n_days, freq='B')
        pool = ['SH%06d' % (600000 + i) for i in range(n_pool)]
        rows, blocks = [], []
        for d in dates:
            n = rng.randint(int(n_pool * 0.8), n_pool + 1)
            for p in sorted(rng.choice(pool, n, replace=False)):
                rows.append((p, d))
            blocks.append(rng.randn(n, T, F).astype(np.float32))
        self.data = np.concatenate(blocks)
        self._index = pd.MultiIndex.from_tuples(rows, names=['instrument', 'datetime'])

    def get_index(self): return self._index
    def __len__(self): return len(self._index)
    def __getitem__(self, i): return self.data[i]


ds = Mock()
EPOCHS = 3


def build(seed, order=None):
    kw = dict(n_epochs=1, lr=1e-4, GPU=None, seed=seed, train_stop_loss_thred=-1.0,
              save_path=tempfile.gettempdir(), save_prefix='ord')
    if order is not None:
        kw['order_seed'] = order
    m = BaselineModel('gru', d_feat=158, **kw)
    params = torch.cat([p.detach().flatten() for p in m.model.parameters()])
    L = m._init_data_loader(ds, shuffle=True, drop_last=True)
    orders = []
    for _ in range(EPOCHS):
        for _b in L:
            pass
        orders.append(L.sampler.batch_order.copy())
    return params, np.concatenate(orders)


p_a, o_a = build(0, 5)
p_b, o_b = build(1, 5)
assert (o_a == o_b).all(), '顺序种子相同，日期顺序却不同'
assert not torch.equal(p_a, p_b), '初始化种子不同，权重却相同'
print('[OK] 顺序种子相同、初始化种子不同 -> 日期顺序一致，初始权重不同')

p_c, o_c = build(0, 6)
assert torch.equal(p_a, p_c), '初始化种子相同，权重却不同'
assert not (o_a == o_c).all(), '顺序种子不同，日期顺序却相同'
print('[OK] 初始化种子相同、顺序种子不同 -> 初始权重一致，日期顺序不同')

p_d, o_d = build(3)
p_e, o_e = build(3, 3)
assert torch.equal(p_d, p_e) and (o_d == o_e).all(), 'order_seed=seed 应与不传完全等价'
print('[OK] order_seed 取与 seed 相同的值，与不传逐位等价')

# 不传 order_seed 时，必须等于「只做 np.random.seed(s) / torch.manual_seed(s)」的原始语义
np.random.seed(3)
exp = []
for _ in range(EPOCHS):
    idx = np.arange(len(ds.get_index().get_level_values('datetime').unique()))
    np.random.shuffle(idx)
    exp.append(idx)
assert (o_d == np.concatenate(exp)).all(), '不传 order_seed 时日期顺序与原始语义不符'
torch.manual_seed(3)
ref = torch.cat([p.detach().flatten() for p in GRUNet(d_feat=158).parameters()])
assert torch.equal(p_d, ref), '不传 order_seed 时初始权重与原始语义不符'
print('[OK] 不传 order_seed：日期顺序与初始权重都与原始语义逐位一致')
print('\n全部通过')
