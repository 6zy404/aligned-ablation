"""r3_industry_06a.py / r3_industry_06b.py / r3_industry_06c.py 共用的工具函数（2026-10-10，第三轮审稿 06a–06c 的 611 天复算）。
本文件不单独运行、不产出结果文件。
  load_store(U, tags)   读 preds/{U}_{tag}.npz（619 天逐股预测），核对各组 labels/cut/dates/inst 完全一致，
                        并断言 611 天窗口的起点：dates[i0] == '2020-07-01'、剩余 611 天、cut[i0] == 2400 / 6400。
  day_labels(...)       逐日按计入日期取申万一级标签（IndustryGraph.industry_of，与 index_for / adj_for 同一调用路径），查不到为 None。
  loader_days(U, part)  读 data/opensource/{U}_dl_{part}.pkl，只取每日股票列表（与 DailyBatchSamplerRandom 的日切分一致）。
  RicCtx / ric          逐日 RankIC：日内平均秩的 Pearson，丢 NaN 标签，与 base_model.calc_ic 的 spearman 口径相同。
  WithinCtx / within    平移不变的行业内 Spearman：预测与标签都在（日, 行业）组内取平均秩并组内中心化，
                        只用有效标签数 ≥3 的组，逐日合并求相关（与 内部复核记录 定义相同）。
  hac_p(x, L)           逐日均值的 Newey–West（Bartlett 核，lag L）正态近似双侧 p，与 analyze_D.dm_hac 相同。
窗口常量：START=2020-07-01（611 天首日），SWITCH=2021-07-30（申万 2021 版生效日）。
"""
import os, sys, gc, pickle
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
START, END, SWITCH = '2020-07-01', '2022-12-30', '2021-07-30'
N619, N611 = 619, 611
CUT0 = {'csi300': 2400, 'csi800': 6400}
OUTDIR = os.path.join(ROOT, 'r3_out')


def open_out(topic):
    """打开 r3_out/<topic>_output.txt（覆盖写），返回 (文件, say)。"""
    os.makedirs(OUTDIR, exist_ok=True)
    f = open(os.path.join(OUTDIR, '%s_output.txt' % topic), 'w', encoding='utf-8')

    def say(*a):
        s = ' '.join(str(x) for x in a)
        print(s, flush=True); f.write(s + '\n'); f.flush()
    return f, say


def load_store(U, tags):
    """返回 dict：labels[N] float64、cut[620]、dates[619]、inst[N]、day[N]（行所属日下标）、i0（611 天首日下标）、
    P[tag] = [16, N] float32 预测。所有组必须共用同一份 labels/cut/dates/inst，种子 0..15。"""
    Z = {t: np.load(os.path.join(ROOT, 'preds', '%s_%s.npz' % (U, t))) for t in tags}
    z0 = Z[tags[0]]
    labels, cut, dates, inst = z0['labels'], z0['cut'], z0['dates'], z0['inst']
    for t in tags:
        z = Z[t]
        assert np.array_equal(z['labels'], labels, equal_nan=True), (U, t, 'labels')
        for k in ('cut', 'dates', 'inst'):
            assert np.array_equal(z[k], z0[k]), (U, t, k)
        assert list(z['seeds']) == list(range(16)), (U, t, z['seeds'])
        assert z['preds'].shape == (16, len(labels)), (U, t, z['preds'].shape)
    assert len(dates) == N619 and len(cut) == N619 + 1 and cut[-1] == len(labels)
    i0 = int(np.searchsorted(dates, START))
    assert dates[i0] == START and len(dates) - i0 == N611 and int(cut[i0]) == CUT0[U] and dates[-1] == END, \
        (U, i0, dates[i0], len(dates) - i0, cut[i0])
    day = np.repeat(np.arange(N619), np.diff(cut))
    return dict(labels=labels.astype(np.float64), cut=cut, dates=dates, inst=inst, day=day, i0=i0,
                P={t: Z[t]['preds'] for t in tags})


def day_labels(ig, inst, dates, cut):
    """逐日真实申万一级标签（object 数组，None = 查不到）。"""
    lab = np.empty(len(inst), dtype=object)
    for t in range(len(dates)):
        a, b = int(cut[t]), int(cut[t + 1])
        lab[a:b] = ig.industry_of([str(x) for x in inst[a:b]], str(dates[t]))
    return lab


def loader_days(U, part):
    """[(Timestamp, [instrument, ...]), ...]，按日期升序；读完即释放 loader 以省内存。"""
    with open(os.path.join(ROOT, 'data', 'opensource', '%s_dl_%s.pkl' % (U, part)), 'rb') as f:
        dl = pickle.load(f)
    idx = dl.get_index()
    df = pd.DataFrame({'dt': idx.get_level_values('datetime'), 'inst': idx.get_level_values('instrument')})
    del dl, idx; gc.collect()
    return [(pd.Timestamp(dt), list(g.inst)) for dt, g in df.groupby('dt', sort=True)]


def _grank(key, x):
    return pd.Series(x).groupby(key).rank(method='average').to_numpy()


def _corr_by(key, a, b, n):
    num = np.bincount(key, a * b, n)
    return num / np.sqrt(np.bincount(key, a * a, n) * np.bincount(key, b * b, n))


class RicCtx:
    """逐日 RankIC 的上下文：mask 可额外限定参与打分的股票（例如只用训练期见过标签的股票）。"""

    def __init__(self, y, day, nday, mask=None):
        v = ~np.isnan(y)
        if mask is not None:
            v &= mask
        self.v, self.d, self.nday = v, day[v], nday
        n = np.bincount(self.d, minlength=nday)
        self.mid = (n[self.d] + 1) / 2.0
        self.ry = _grank(self.d, y[v]) - self.mid

    def ric(self, p):
        p = np.asarray(p, np.float64)[self.v]
        assert not np.isnan(p).any()
        return _corr_by(self.d, _grank(self.d, p) - self.mid, self.ry, self.nday)


class WithinCtx:
    """平移不变的行业内 Spearman：组 = (日, 一级行业)，无标签的股票各自成组（规模 1，被 ≥3 的条件排除）。"""

    def __init__(self, y, day, lab, nday, min_size=3):
        v = ~np.isnan(y)
        codes = pd.Series(lab[v]).map(lambda s: -1 if s is None else int(s)).to_numpy()
        u = codes < 0
        codes[u] = 1000 + np.arange(u.sum())                 # 无标签 → 独立的单点组
        d = day[v]
        key = d.astype(np.int64) * 10 ** 8 + codes
        _, gi, cnt = np.unique(key, return_inverse=True, return_counts=True)
        self.v, self.d, self.gi, self.cnt, self.nday = v, d, gi, cnt, nday
        self.keep = cnt[gi] >= min_size
        self.mid = (cnt[gi] + 1) / 2.0
        self.ryw = _grank(gi, y[v]) - self.mid

    def group_mean(self, p):
        """（日, 行业）组内的预测均值，按行展开（只在有效标签行上）。"""
        x = np.asarray(p, np.float64)[self.v]
        return (np.bincount(self.gi, x) / self.cnt)[self.gi]

    def within(self, p, lam=0.0):
        x = np.asarray(p, np.float64)[self.v]
        if lam:
            x = x + lam * (np.bincount(self.gi, x) / self.cnt)[self.gi]
        rpw = _grank(self.gi, x) - self.mid
        k = self.keep
        return _corr_by(self.d[k], rpw[k], self.ryw[k], self.nday)


def hac_p(x, L=5):
    x = np.asarray(x, float); T = len(x); e = x - x.mean()
    lrv = e @ e / T + 2 * sum((1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T for l in range(1, L + 1))
    return 2 * stats.norm.sf(abs(x.mean() / np.sqrt(lrv / T)))


def seed_stat(d, wil=False):
    """种子层面配对差 d[16]：均值、SD、为正个数、单样本 t 的 p（可选 Wilcoxon）。"""
    d = np.asarray(d, float)
    s = '%+.5f (SD %.5f, >0 %2d/16, t p=%#.2g' % (d.mean(), d.std(ddof=1), (d > 0).sum(),
                                                  stats.ttest_1samp(d, 0).pvalue if d.std() > 0 else 1.0)
    if wil:
        s += ', Wilcoxon p=%#.2g' % stats.wilcoxon(d).pvalue
    return s + ')'
