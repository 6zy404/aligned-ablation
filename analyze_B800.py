"""B800：CSI800 上真实行业图 vs 随机图（GAT，统一协议，16 种子），与 results_csi800/base_* 按种子配对。
数据：backup_server/results_B800/{graph_gat,graph_gat_rand}_{seed}.csv（从服务器下载后）。
先核对：两组各 16 个结果齐全、universe=csi800、n_epoch=25 且跑满、graph_mode=gat、shuffle_seed 真实图为空 / 随机图为 42。
对照 CSI300（数字台账 #25 #26）一并打印。"""
import math, numpy as np, pandas as pd
from scipy import stats

R, B0 = 'backup_server/results_B800', 'backup_server/results_csi800'
rd = lambda p: pd.read_csv(p).iloc[0]
base = pd.DataFrame([rd('%s/base_%d.csv' % (B0, s)) for s in range(16)])
gat = pd.DataFrame([rd('%s/graph_gat_%d.csv' % (R, s)) for s in range(16)])
rnd = pd.DataFrame([rd('%s/graph_gat_rand_%d.csv' % (R, s)) for s in range(16)])

print('=== 核对 ===')
for name, d, shuf in (('真实图', gat, ''), ('随机图', rnd, '42')):
    ss = sorted(str(x).replace('.0', '') if pd.notna(x) else '' for x in d.shuffle_seed.unique())
    print('  %s：universe %s | n_epoch %s | stopped_at %s | graph_mode %s | shuffle_seed %s | 种子 %s' % (
        name, d.universe.unique(), d.n_epoch.unique(), d.stopped_at_epoch.unique(), d.graph_mode.unique(), ss, sorted(d.seed)))
    assert list(d.universe.unique()) == ['csi800'] and list(d.n_epoch.unique()) == [25] and list(d.stopped_at_epoch.unique()) == [24]
    assert list(d.graph_mode.unique()) == ['gat'] and ss == [shuf] and sorted(d.seed) == list(range(16))
assert list(base.universe.unique()) == ['csi800'] and list(base.n_epoch.unique()) == [25]


def _pow2(tc, df, nc):
    """双侧功效 P(T>tc)+P(T<−tc)，T ~ 非中心 t(df, nc)。与 paper_tables.py 相同。
    2026-10-10：scipy 1.17.1 的 nct.cdf(−tc, df, nc) 在 nc 较大（约 ≥7.5）时返回 nan，原写法把 nan 当成「未达 80%」
    跳过该 n。nan 时左尾改用等价式 nct.sf(tc, df, −nc)，并核对 nc>3、取值在 [0, Φ(−nc)] 内；非 nan 时与原写法逐位相同。"""
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)
    assert not np.isnan(up), ('nct 右尾 nan', tc, df, nc)
    if np.isnan(lo):
        lo = stats.nct.sf(tc, df, -nc)
        assert nc > 3 and 0 <= lo <= stats.norm.cdf(-nc) * (1 + 1e-9), ('nct 左尾 nan 且替代值不可信', tc, df, nc, lo)
    return up + lo


def n_exact(sd, dd):  # 与 verify_all.py / paper_tables.py 相同：非中心 t，双尾，80% 功效
    prev = 0.0
    for n in range(3, 5000):
        df, tc, nc = n - 1, stats.t.ppf(.975, n - 1), dd / (sd / math.sqrt(n))
        p = _pow2(tc, df, nc)   # 2026-10-10：nan 安全；并核对功效随 n 单调不减
        assert p >= prev - 1e-12, ('功效随 n 下降', sd, dd, n, prev, p)
        if p >= .8:
            return n
        prev = p


def report(label, a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    print('  %-22s 均值 %+.5f  更优 %2d/16  配对 t p=%.2g  Wilcoxon p=%.2g  差值 SD %.5f  同种子相关 %+.3f  前 3/5/16 个种子均值 %+.5f / %+.5f / %+.5f' % (
        label, d.mean(), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue, d.std(ddof=1),
        np.corrcoef(a, b)[0, 1], d[:3].mean(), d[:5].mean(), d.mean()))
    return d


for met in ('RankIC', 'IC'):
    print('\n=== CSI800 %s（同种子配对，16 个种子）===' % met)
    print('  均值：MASTER %.5f±%.5f | 真实图 %.5f±%.5f | 随机图 %.5f±%.5f' % (base[met].mean(), base[met].std(ddof=1),
          gat[met].mean(), gat[met].std(ddof=1), rnd[met].mean(), rnd[met].std(ddof=1)))
    dm = report('真实图 − 随机图', gat[met], rnd[met])
    dp = report('真实图 − MASTER', gat[met], base[met])
    report('随机图 − MASTER', rnd[met], base[met])
    if met == 'RankIC' and dm.mean() > 0:
        print('  以实测 真−随 %+.5f 为目标，80%% 功效所需种子：匹配对照 %d 个，对普通基线 %d 个' % (
            dm.mean(), n_exact(dm.std(ddof=1), dm.mean()), n_exact(dp.std(ddof=1), dm.mean())))
print('\n  门控 λ：真实图 %.4f（%.4f–%.4f）| 随机图 %.4f（%.4f–%.4f）' % (gat.lam.mean(), gat.lam.min(), gat.lam.max(),
      rnd.lam.mean(), rnd.lam.min(), rnd.lam.max()))
print('\n对照 CSI300（台账 #26 #25）：真实图−随机图 RankIC +0.00249（16/16，p=6.7e-6，差值 SD 0.00148，同种子相关 0.951）；'
      '真实图−MASTER +0.00255（13/16，p=0.19）；随机图−MASTER +0.00007（p=0.97）；门控 λ 0.165 vs 0.131')
