"""统一协议结果分析（CSI300 / CSI800 同一套算法）。
用法: python analyze_universe.py backup_server/results_csi300 csi300
功效表用【配对差值的标准差】（两配置逐种子相减后的 SD）——
final300.py 曾误用单配置 SD，见 审计清单 #20。"""
import sys, itertools, pandas as pd, numpy as np
from scipy import stats

R, U = sys.argv[1], sys.argv[2]
T = ['gru158', 'lstm158', 'transformer158', 'gru221', 'lstm221', 'transformer221', 'base']
NAME = {'base': 'MASTER(221)'}
# 作者在公开数据上的 5 个种子（performance.xlsx「Train & Test on opensource data」），SD 按 ddof=1 从原始值重算。
# 2026-09-15 修正：原先写死 0.003298 / 0.003665，那是 xlsx std 行的总体标准差（ddof=0），Welch p 因此偏低（0.39 / 0.27 → 0.43 / 0.30，台账 #4、审计 #27）
_X = pd.read_excel('model/performance.xlsx', header=None)
assert str(_X.iloc[10, 0]).startswith('Train & Test on opensource') and _X.iloc[12, 3] == 'RankIC' and _X.iloc[12, 11] == 'RankIC'
AUTHOR = {U: (lambda a: (a.mean(), a.std(ddof=1), len(a)))(_X.iloc[13:18, c].astype(float).values) for U, c in (('csi300', 3), ('csi800', 11))}
DELTAS = (0.002, 0.004, 0.006, 0.010)

rows = []
for t in T:
    for s in range(16):
        r = pd.read_csv('%s/%s_%d.csv' % (R, t, s)).iloc[0]
        rows.append(dict(tag=t, seed=s, universe=r['universe'], n_epoch=int(r['n_epoch']), RankIC=float(r['RankIC'])))
d = pd.DataFrame(rows)
print('=== %s 完整性 ===' % U)
print('行数 %d | universe %s | n_epoch %s | 每配置种子数 %s' % (len(d), d.universe.unique(), d.n_epoch.unique(), d.groupby('tag').size().unique()))
assert len(d) == 112 and list(d.universe.unique()) == [U] and list(d.n_epoch.unique()) == [25]
M = d.pivot(index='seed', columns='tag', values='RankIC')[T]

print('\n=== %s 方差谱（lr=1e-5，固定 25 轮，16 种子）===' % U)
sp = pd.DataFrame([dict(配置=NAME.get(t, t), 均值=M[t].mean(), 标准差=M[t].std(ddof=1),
                        变异系数=M[t].std(ddof=1) / M[t].mean(), 最小=M[t].min(), 最大=M[t].max()) for t in T])
print(sp.to_string(index=False, float_format=lambda x: '%.5f' % x))
print('标准差 %.5f–%.5f（%.1f 倍）  均值 %.5f–%.5f（%.1f 倍）' % (sp.标准差.min(), sp.标准差.max(), sp.标准差.max() / sp.标准差.min(),
      sp.均值.min(), sp.均值.max(), sp.均值.max() / sp.均值.min()))

print('\n=== 输入维度 221 vs 158（同架构同种子配对；3 次检验，Bonferroni 阈值 0.0167）===')
for a in ('gru', 'lstm', 'transformer'):
    df_ = M[a + '221'] - M[a + '158']
    print('  %-12s %+.5f  更优 %2d/16  配对 t p=%.2g  Wilcoxon p=%.2g' % (a, df_.mean(), (df_ > 0).sum(),
          stats.ttest_rel(M[a + '221'], M[a + '158']).pvalue, stats.wilcoxon(df_).pvalue))

def n_needed(s, dd):
    return next((n for n in range(3, 3000) if 1 - stats.t.cdf(stats.t.ppf(0.975, n - 1) - dd / (s / np.sqrt(n)), n - 1) >= 0.8), None)

pairs = []
for a, b in itertools.combinations(T, 2):
    dsd = (M[b] - M[a]).std(ddof=1)
    pairs.append(dict(A=a, B=b, 差值SD=dsd, 单配置SD均值=(M[a].std(ddof=1) + M[b].std(ddof=1)) / 2,
                      Pearson=np.corrcoef(M[a], M[b])[0, 1], **{'n@%.3f' % dd: n_needed(dsd, dd) for dd in DELTAS}))
P = pd.DataFrame(pairs); P.to_csv('power_pairs_%s.csv' % U, index=False)
print('\n=== 功效表（配对差值 SD，21 对；α=0.05 双侧，功效 80%%）→ power_pairs_%s.csv ===' % U)
print('差值SD 中位 %.5f（%.5f–%.5f）；差值SD/单配置SD 中位 %.2f（%.2f–%.2f）' % (P.差值SD.median(), P.差值SD.min(), P.差值SD.max(),
      (P.差值SD / P.单配置SD均值).median(), (P.差值SD / P.单配置SD均值).min(), (P.差值SD / P.单配置SD均值).max()))
for dd in DELTAS:
    c = P['n@%.3f' % dd]
    print('  Δ=%.3f  需 %3d–%3d 个种子（中位 %d，四分位 %d–%d）' % (dd, c.min(), c.max(), int(c.median()), int(c.quantile(.25)), int(c.quantile(.75))))

print('\n=== 同种子跨配置相关（种子效应是否共享）===')
C = M.corr(method='spearman').values; iu = np.triu_indices(7, 1); obs = C[iu].mean()
rng = np.random.default_rng(0)
null = [M.apply(lambda c: rng.permutation(c.values)).corr(method='spearman').values[iu].mean() for _ in range(2000)]
print('Spearman 21 对均值 %.3f（%.3f ~ %.3f）；Pearson 均值 %.3f；置换 2000 次 p=%.4f' % (obs, C[iu].min(), C[iu].max(),
      M.corr().values[iu].mean(), (np.array(null) >= obs).mean()))
Z = ((M - M.mean()) / M.std(ddof=1)).mean(axis=1)
print('每种子 7 配置平均标准化成绩: ' + ' '.join('s%d:%+.2f' % (s, v) for s, v in Z.items()))

m, sd, n = AUTHOR[U]; x = M['base']
se = np.sqrt(sd ** 2 / n + x.var(ddof=1) / 16)
dfw = se ** 4 / ((sd ** 2 / n) ** 2 / (n - 1) + (x.var(ddof=1) / 16) ** 2 / 15)
print('\n=== MASTER 与作者公开数据结果对齐 ===')
print('本项目 %.5f±%.5f（n=16）vs 作者 %.5f±%.5f（n=%d）：差 %+.5f，Welch p=%.2f' % (x.mean(), x.std(ddof=1), m, sd, n,
      x.mean() - m, 2 * stats.t.sf(abs(x.mean() - m) / se, dfw)))
