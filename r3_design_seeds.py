"""台账 #73 设计阶段种子与正式实验的重叠（2026-10-12 新增；第五轮 SPEC5 3.7，计算机类期刊复核报告 C2）。只用 CPU，只读输入。

背景：图分支（GAT）是在旧协议（阈值早停、本机 GPU、619 天打分）下用 CSI300 seeds 0–4 定下来的（config.md 第十三节），
      随后同一协议补到 seeds 0–15（第十四节，台账 #6）。正式实验（统一协议 25 轮、服务器 GPU）也用 seeds 0–15。
      种子固定初始权重与数据顺序，所以要量化正式实验的逐种子增益在多大程度上重复了设计阶段的随机实现。
(1) 设计阶段逐种子增益 graph_gat − base（experiments.csv：csi300、n_epoch=40，旧协议，619 天）与正式三种设计逐种子增益
    （611 天：普通 real − base；对齐 real_si − base；匹配 real − rand）的 Pearson 相关（另附 Spearman）；
    另附设计阶段与正式实验同一臂之间的逐种子 RankIC 相关（base 对 base、graph_gat 对 real、graph_gat 对 real_si）。
(2) 正式三种设计按 seeds 0–4（设计阶段用过）与 seeds 5–15 分组：均值、正数个数、单样本 t 与 Wilcoxon p、两组 Welch p；两个股票池。
(3) 设计阶段本身：seeds 0–4 与 0–15 的均值、正数个数、配对 t p（与 config.md 第十三、十四节及台账 #6 的 +0.00233、p=0.147 核对）。
输入：experiments.csv；w611/analyze_SI_{csi300,csi800}.csv（611 天逐种子 RankIC，列 base real rand real_si rand_si），
      并与 preds/{U}_{tag}_daily.csv 的 611 天逐种子均值核对（差 < 1e-12）。
输出：r3_out/design_seeds_output.txt（每次运行重写）、r3_out/design_seeds.csv（逐种子增益）。
用法（在 MASTER/ 下；脚本先切到自身所在目录，从 w611/ 用 ../r3_design_seeds.py 调用结果相同）：
  PYTHONIOENCODING=utf-8 python r3_design_seeds.py
"""
import os
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUTD = os.path.join(ROOT, 'r3_out')
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'design_seeds_output.txt'), 'w', encoding='utf-8')


def say(s=''):
    print(s, flush=True)
    out.write(s + '\n'); out.flush()


START = '2020-07-01'
SEEDS = list(range(16))
EARLY, LATE = list(range(5)), list(range(5, 16))
COLS = {'base': 'base', 'real': 'graph_gat', 'rand': 'graph_gat_rand', 'real_si': 'graph_gat_si', 'rand_si': 'graph_gat_rand_si'}
DESIGNS = [('普通 plain   real − base', 'real', 'base'),
           ('对齐 aligned real_si − base', 'real_si', 'base'),
           ('匹配 matched real − rand', 'real', 'rand')]

# ---------------------------------------------------------------- 设计阶段（旧协议，619 天）
ex = pd.read_csv('experiments.csv')
e = ex[(ex.universe == 'csi300') & (ex.n_epoch == 40) & ex.tag.isin(['base', 'graph_gat'])]
assert not e.duplicated(['tag', 'seed']).any(), '设计阶段同一 tag、seed 有重复行'
P = e.pivot(index='seed', columns='tag', values='RankIC')
assert list(P.index) == SEEDS and P.notna().all().all(), P
old_gain = P['graph_gat'] - P['base']
say('=' * 100)
say('(0) 设计阶段：experiments.csv，csi300，n_epoch=40（旧协议：阈值早停、本机 GPU、619 天打分），graph_gat − base')
say('=' * 100)
for tg in ('base', 'graph_gat'):
    s = e[e.tag == tg]
    say('  %-9s 训练时间 %s .. %s；停止轮次 %d–%d' % (tg, s.timestamp.min(), s.timestamp.max(),
                                                   s.stopped_at_epoch.min(), s.stopped_at_epoch.max()))
for nm, ss in (('seeds 0–4 ', EARLY), ('seeds 0–15', SEEDS)):
    x = old_gain.loc[ss]
    say('  %s 均值 %+.5f，%d/%d 为正，配对 t p=%.3f' % (nm, x.mean(), (x > 0).sum(), len(x), stats.ttest_1samp(x, 0).pvalue))
say('  seeds 0–4 逐种子增益：' + ', '.join('%+.5f' % v for v in old_gain.loc[EARLY]))
p16 = stats.ttest_1samp(old_gain, 0).pvalue
assert abs(old_gain.mean() - 0.00233) < 5e-6 and abs(p16 - 0.147) < 5e-4, (old_gain.mean(), p16)
say('  核对：seeds 0–15 均值与 p 与台账 #6（+0.00233，p=0.147）一致')

# ---------------------------------------------------------------- 正式实验（611 天）
F = {}
for U in ('csi300', 'csi800'):
    d = pd.read_csv(os.path.join('w611', 'analyze_SI_%s.csv' % U)).set_index('seed')
    assert list(d.index) == SEEDS and set(COLS) <= set(d.columns), (U, d.columns)
    for c, tag in COLS.items():
        q = pd.read_csv(os.path.join('preds', '%s_%s_daily.csv' % (U, tag)))
        q = q[q.date >= START]
        n = q.groupby('seed').size()
        assert list(n.index) == SEEDS and (n == 611).all(), (U, tag, n.unique())
        g = q.groupby('seed').RIC.mean()
        assert np.abs(g.values - d[c].values).max() < 1e-12, (U, c, np.abs(g.values - d[c].values).max())
    F[U] = d
say('\n核对：w611/analyze_SI_{csi300,csi800}.csv 的 5 列与 preds/*_daily.csv 的 611 天逐种子均值逐项一致（差 < 1e-12）')

say('\n' + '=' * 100)
say('(1) 设计阶段逐种子增益（CSI300，旧协议，619 天）与正式实验逐种子增益（CSI300，611 天）的相关，n=16')
say('=' * 100)
d = F['csi300']
R = {}
for nm, a, b in DESIGNS:
    x = d[a] - d[b]
    pr, pp = stats.pearsonr(old_gain.values, x.values)
    sr, sp = stats.spearmanr(old_gain.values, x.values)
    R[a + '-' + b] = pr
    say('  %-28s Pearson %.3f（p=%.2g）  Spearman %.3f（p=%.2g）' % (nm, pr, pp, sr, sp))
say('  同一臂的逐种子 RankIC 相关（设计阶段 619 天 vs 正式 611 天）：')
for nm, a, b in (('base 对 base', 'base', 'base'), ('graph_gat 对 real（普通图模型）', 'graph_gat', 'real'),
                 ('graph_gat 对 real_si（对齐图模型）', 'graph_gat', 'real_si')):
    pr, pp = stats.pearsonr(P[a].values, d[b].values)
    say('    %-36s Pearson %.3f（p=%.2g）' % (nm, pr, pp))

say('\n' + '=' * 100)
say('(2) 正式三种设计按种子分组（611 天）：seeds 0–4（设计阶段用过）与 seeds 5–15')
say('=' * 100)
rows = []
for U in ('csi300', 'csi800'):
    d = F[U]
    for nm, a, b in DESIGNS:
        x = d[a] - d[b]
        lo, hi = x.loc[EARLY], x.loc[LATE]
        t_hi = stats.ttest_1samp(hi, 0).pvalue
        w_hi = stats.wilcoxon(hi).pvalue
        welch = stats.ttest_ind(lo, hi, equal_var=False).pvalue
        say('  %s %-28s 0–4 %+.5f（%d/5 >0）| 5–15 %+.5f（SD %.5f，%d/11 >0，t p=%.2g，Wilcoxon p=%.2g）| 全部 16 %+.5f | 两组 Welch p=%.2f' % (
            U, nm, lo.mean(), (lo > 0).sum(), hi.mean(), hi.std(ddof=1), (hi > 0).sum(), t_hi, w_hi, x.mean(), welch))
        for s in SEEDS:
            rows.append(dict(universe=U, design=a + '-' + b, seed=s, gain_611=x.loc[s],
                             design_stage_gain_619=old_gain.loc[s] if U == 'csi300' else np.nan))

pd.DataFrame(rows).to_csv(os.path.join(OUTD, 'design_seeds.csv'), index=False)
say('\n输出：r3_out/design_seeds_output.txt、r3_out/design_seeds.csv')
out.close()
