"""D：逐日检验会不会制造假信号。
数据：backup_server/daily_ic/{universe}_{tag}.csv（daily_ic.py 产出，逐日均值已与记录核对）。
(1) 同配置不同种子——方法完全相同，任何「显著」都是把训练随机性当成了方法差异；
(2) 模仿 RankGLU「代表性种子」做法：对种子层面不显著的 GRU/LSTM 输入维度对比，逐个种子单独做逐日检验。
检验：逐日配对 t、Wilcoxon、DM（Newey–West HAC，Bartlett 核，lag 5，正态近似），与 RankGLU 表 5 相同。"""
import itertools, sys
import numpy as np, pandas as pd
from scipy import stats

T = ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']
LAG, ALPHA = 5, 0.05


def dm_hac(d, lag=LAG):
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    v = e @ e / n
    for l in range(1, lag + 1):
        v += 2 * (1 - l / (lag + 1)) * (e[l:] @ e[:-l]) / n
    z = d.mean() / np.sqrt(v / n)
    return 2 * stats.norm.sf(abs(z))


def tests(x, y):
    d = x - y
    return dict(diff=d.mean(), p_t=stats.ttest_rel(x, y).pvalue, p_w=stats.wilcoxon(d).pvalue, p_dm=dm_hac(d))


def load(U):
    D = {t: pd.read_csv('backup_server/daily_ic/%s_%s.csv' % (U, t)) for t in T}
    ref = D[T[0]][D[T[0]].seed == 0].date.values
    for t, df in D.items():                          # 完整性：每个模型天数相同、日期逐一对齐
        assert sorted(df.seed.unique()) == list(range(16)), (U, t)
        for s in range(16):
            assert (df[df.seed == s].date.values == ref).all(), (U, t, s)
    return D, len(ref)


out = []
for U in ('csi300', 'csi800'):
    D, ndays = load(U)
    print('\n' + '=' * 90 + '\n%s：7 配置 × 16 种子 × %d 天，日期全部对齐' % (U, ndays))
    for metric in ('IC', 'RIC'):
        rows = []
        for t in T:
            S = {s: D[t][D[t].seed == s][metric].values for s in range(16)}
            for a, b in itertools.combinations(range(16), 2):
                r = tests(S[a], S[b]); r.update(tag=t, a=a, b=b, disjoint=(b == a + 1 and a % 2 == 0)); rows.append(r)
        R = pd.DataFrame(rows); R['universe'] = U; R['metric'] = metric; out.append(R)
        print('\n[%s | 逐日 %s] 同配置不同种子（方法相同）被判「显著」(p<0.05) 的比例' % (U, metric))
        print('  %-15s %8s %8s %8s   %s' % ('配置', '逐日t', 'Wilcoxon', 'DM-HAC', '互不重叠 8 对的 DM-HAC'))
        for t in T + ['全部']:
            g = R if t == '全部' else R[R.tag == t]; gd = g[g.disjoint]
            print('  %-15s %7.0f%% %7.0f%% %7.0f%%   %d/%d' % (t, (g.p_t < ALPHA).mean() * 100, (g.p_w < ALPHA).mean() * 100,
                  (g.p_dm < ALPHA).mean() * 100, (gd.p_dm < ALPHA).sum(), len(gd)))
        print('  （全部 %d 对；名义假阳性率应为 5%%）' % len(R))

    print('\n[%s] 模仿「代表性种子」：输入维度 221−158，每个种子单独做逐日检验，数 16 个种子中「显著为正 / 显著为负」' % U)
    for metric in ('IC', 'RIC'):
        for arch in ('gru', 'lstm', 'transformer'):
            a, b = D[arch + '221'], D[arch + '158']
            seed_level = stats.ttest_rel(a.groupby('seed')[metric].mean(), b.groupby('seed')[metric].mean()).pvalue
            per = []
            for s in range(16):
                x, y = a[a.seed == s][metric].values, b[b.seed == s][metric].values
                r = tests(x, y); r['p_dm10'] = dm_hac(x - y, 10); per.append(r)
            cnt = lambda k: (sum(r[k] < ALPHA and r['diff'] > 0 for r in per), sum(r[k] < ALPHA and r['diff'] < 0 for r in per))
            print('  %-3s %-11s 种子层面 p=%-8.2g | 逐日t 正%2d 负%2d | Wilcoxon 正%2d 负%2d | DM(5) 正%2d 负%2d | DM(10) 正%2d 负%2d'
                  % ((metric, arch, seed_level) + cnt('p_t') + cnt('p_w') + cnt('p_dm') + cnt('p_dm10')))

pd.concat(out).to_csv('D_pairs.csv', index=False)
print('\n逐对明细写入 D_pairs.csv')
