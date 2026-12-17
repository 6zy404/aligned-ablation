"""
最关键的一条回归:
关掉图开关时,【完整训练 + 预测流程】必须与原版逐位相同。
这条过了,才敢说改动后的代码可以当公平 baseline 用。
"""
import io
import contextlib
import sys
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, '.')


class MockTSDataSampler:
    def __init__(self, n_days=8, n_stock_pool=120, T=8, F=222, seed=0):
        rng = np.random.RandomState(seed)
        dates = pd.date_range("2020-01-01", periods=n_days, freq="B")
        pool = [f"SH{600000 + i:06d}" for i in range(n_stock_pool)]
        rows, blocks = [], []
        for d in dates:
            n = rng.randint(int(n_stock_pool * 0.8), n_stock_pool + 1)
            for p in sorted(rng.choice(pool, n, replace=False)):
                rows.append((p, d))
            blocks.append(rng.randn(n, T, F).astype(np.float32))
        self.data = np.concatenate(blocks, axis=0)
        self._index = pd.MultiIndex.from_tuples(
            rows, names=["instrument", "datetime"])

    def get_index(self):
        return self._index

    def __len__(self):
        return len(self._index)

    def __getitem__(self, i):
        return self.data[i]


CFG = dict(d_feat=158, d_model=64, t_nhead=4, s_nhead=2,
           T_dropout_rate=0.3, S_dropout_rate=0.3,
           gate_input_start_index=158, gate_input_end_index=221,
           beta=5, n_epochs=3, lr=1e-4, GPU=None, seed=0,
           train_stop_loss_thred=0.95, save_path=__import__('tempfile').gettempdir(), save_prefix='reg')

ds = MockTSDataSampler(n_days=8, seed=7)
dv = MockTSDataSampler(n_days=4, seed=8)


def run(cls, **kw):
    torch.manual_seed(42)
    np.random.seed(42)
    m = cls(**CFG, **kw)
    torch.manual_seed(42)
    np.random.seed(42)
    m.fit(ds, None)
    torch.manual_seed(42)
    np.random.seed(42)
    p, met = m.predict(dv)
    return p.values, met


from master import MASTERModel
from orig.master import MASTERModel as OrigModel

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    a, ma = run(MASTERModel, use_graph=False)       # 新代码,图关闭
    b, mb = run(OrigModel)                          # 原版

d = np.abs(a - b).max()
print(f"预测值最大逐元素差异 : {d:.3e}")
print(f"IC   新 {ma['IC']:.6f}  原 {mb['IC']:.6f}")
print(f"RIC  新 {ma['RIC']:.6f}  原 {mb['RIC']:.6f}")
assert d == 0.0, f"不一致! 差异 {d}"
assert ma['IC'] == mb['IC'] and ma['RIC'] == mb['RIC'], "指标不一致!"
print("\n[OK] use_graph=False 时,完整训练+预测流程与原版逐位相同")
print("     -> 改动后的代码可以直接当公平 baseline")

# 反向确认:开启图之后结果必须不同,否则说明图根本没起作用
sys.path.insert(0, '.')
from industry_graph import IndustryGraph
import tempfile
import os

rng = np.random.RandomState(0)
insts = ds.get_index().get_level_values("instrument").unique()
p = os.path.join(tempfile.gettempdir(), "_reg_ind.csv")
pd.DataFrame({
    "股票代码": [i[2:] for i in insts],
    "计入日期": ["2005-01-01"] * len(insts),
    "行业代码": [f"{rng.randint(10, 18):02d}0101" for _ in insts],
}).to_csv(p, index=False, encoding="utf-8-sig")
ig = IndustryGraph(p, level=1, verbose=False)

with contextlib.redirect_stdout(buf):
    c, mc = run(MASTERModel, use_graph=True, industry_graph=ig)
d2 = np.abs(c - b).max()
print(f"\n开启图后与原版的差异 : {d2:.3e}  (必须 > 0)")
assert d2 > 1e-8, "开了图却毫无变化 —— 图没有真正接入!"
print("[OK] 开启图确实改变了结果")
print("\n全部通过")
