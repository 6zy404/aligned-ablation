"""逐日检验的真实检验水平（2026-09-29，回应第二份审阅意见 3.5）。
问题：DM-HAC(lag 5) 仍把 7%–16% 的「同方法不同种子」对判为显著（台账 #20）。这一部分是检验本身在这种相关结构下失真
（自相关、厚尾、异方差），还是两个具体模型确实排得不一样？把两者拆开。
做法：对每一对的逐日差值序列 d_t（619 天），在零假设「均值为 0、相关结构照旧」下做循环分块自助（circular block bootstrap）：
  先把序列减去自身均值（强制零假设成立），按块长 L 循环抽块拼成同样长度的序列，重算 DM-HAC 统计量 z*；
  重复 B 次，得到 z 在零假设下的经验分布；观测 z 的自助 p 值 = |z*| ≥ |z| 的比例。
  这样校准后的检验，其名义水平就是正确的（对该序列的相关结构而言）。
读法：校准后的拒绝率 ≈ 5% → 原来 7%–16% 里超出 5% 的部分是检验失真；校准后仍明显高于 5% → 两个模型确实不同。
另报告：在零假设下 DM-HAC 的实际拒绝率（自助分布中 |z*| > 1.96 的比例的平均）= 该检验的真实水平。
块长 L 取 10（覆盖 5 日标签重叠的两倍）并用 L=20 复核；B=999；种子固定。
用法：python analyze_bootstrap.py [--shared-idx]。输出 analyze_bootstrap_output.txt、analyze_bootstrap_rates.csv（供表 7 加行）。
2026-10-10（第三份审阅意见 02，复核者发现）：原实现让同一池同一指标的 840 对共用一组块下标，自助的蒙特卡洛误差在整格内同向，
  不会随 840 对平均掉（换随机种子时 CSI800 RankIC 校准拒绝率在 11.5–13.1% 之间摆动）。现改为每对各抽一组块下标（默认）。
  旧口径保留为 --shared-idx 开关：在 MASTER/ 下用原 619 天输入加 --shared-idx 运行，可逐位复现 2026-09-29 的旧输出。"""
import itertools, sys, time
import numpy as np, pandas as pd
from scipy import stats
T = ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']
LAG, ALPHA, B = 5, 0.05, 999
SHARED_IDX = '--shared-idx' in sys.argv     # 2026-10-10：True = 旧口径（每格共用一组下标）；默认 False = 每对独立下标
rng = np.random.default_rng(20260929)
out = open('analyze_bootstrap_output.txt', 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()

def hac_z(D, lag=LAG):
    """D: (B, n) 或 (n,)。返回每行的 DM-HAC z 统计量（Bartlett 核，lag 阶）。"""
    D = np.atleast_2d(np.asarray(D, float)); n = D.shape[1]
    E = D - D.mean(1, keepdims=True)
    v = (E * E).sum(1) / n
    for l in range(1, lag + 1):
        v = v + 2 * (1 - l / (lag + 1)) * (E[:, l:] * E[:, :-l]).sum(1) / n
    return D.mean(1) / np.sqrt(v / n)

def cbb_indices(n, L, B, rng):
    """循环分块自助的下标矩阵 (B, n)：每行由 ceil(n/L) 个起点随机的长度 L 的块拼成，超出部分截断。"""
    nb = int(np.ceil(n / L))
    starts = rng.integers(0, n, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % n
    return idx.reshape(B, nb * L)[:, :n]

def load(U):
    D = {t: pd.read_csv('backup_server/daily_ic/%s_%s.csv' % (U, t)) for t in T}
    ref = D[T[0]][D[T[0]].seed == 0].date.values
    for t, df in D.items():
        assert sorted(df.seed.unique()) == list(range(16)), (U, t)
        for s in range(16):
            assert (df[df.seed == s].date.values == ref).all(), (U, t, s)
    return D, len(ref)

rates = []
t0 = time.time()
say('块下标：%s' % ('每格 840 对共用一组（旧口径 --shared-idx）' if SHARED_IDX else '每对独立抽取（2026-10-10 起的默认口径）'))
for U in ('csi300', 'csi800'):
    D, n = load(U)
    say('\n==================== %s：7 配置 × 120 对 × %d 天 ====================' % (U, n))
    for metric in ('IC', 'RIC'):
        for L in (10, 20):
            if SHARED_IDX:
                IDX = cbb_indices(n, L, B, rng)      # 旧口径：同一组块下标用于该池该指标的全部 840 对
            rej_dm = rej_boot = 0; size_null = []; pboot = []
            for t in T:
                S = {s: D[t][D[t].seed == s][metric].values for s in range(16)}
                for a, b in itertools.combinations(range(16), 2):
                    d = S[a] - S[b]
                    z = float(hac_z(d)[0]); e = d - d.mean()
                    if not SHARED_IDX:
                        IDX = cbb_indices(n, L, B, rng)  # 2026-10-10：每对独立下标，各对的蒙特卡洛误差相互独立，不再整格同向
                    zb = hac_z(e[IDX])                               # 零假设下的 B 个统计量
                    p = (np.sum(np.abs(zb) >= abs(z)) + 1) / (B + 1)
                    pboot.append(p)
                    rej_dm += (2 * stats.norm.sf(abs(z)) < ALPHA)
                    rej_boot += (p < ALPHA)
                    size_null.append(np.mean(np.abs(zb) > stats.norm.ppf(1 - ALPHA / 2)))
            npair = len(pboot)
            r = dict(universe=U, metric=metric, L=L, n_pairs=npair, dm_reject=rej_dm / npair,
                     boot_reject=rej_boot / npair, dm_true_size=float(np.mean(size_null)))
            rates.append(r)
            say('  %s L=%2d  DM-HAC 名义 5%% 拒绝率 %5.1f%%   DM-HAC 在零假设下的真实水平 %5.1f%%   分块自助校准后拒绝率 %5.1f%%   （%d 对，%.0f 秒）' % (
                metric, L, 100 * r['dm_reject'], 100 * r['dm_true_size'], 100 * r['boot_reject'], npair, time.time() - t0))
R = pd.DataFrame(rates); R.to_csv('analyze_bootstrap_rates.csv', index=False)
say('\n解读：')
for (U, m), g in R.groupby(['universe', 'metric']):
    g10 = g[g.L == 10].iloc[0]
    say('  %s %s：DM-HAC 拒绝 %.1f%%，其中检验失真贡献约 %.1f 个百分点（真实水平 %.1f%% − 名义 5%%），校准后仍有 %.1f%% 的种子对确实不同' % (
        U, m, 100 * g10.dm_reject, 100 * (g10.dm_true_size - ALPHA), 100 * g10.dm_true_size, 100 * g10.boot_reject))
out.close()
