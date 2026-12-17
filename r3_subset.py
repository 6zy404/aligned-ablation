"""第三份审阅意见 01（复核者「遗漏二」）：CSI800 模型只在当天不属于 CSI300 截面的股票上计分（2026-10-10）。
目的：图分支的设计（标量 -> GAT、门控 0.1）只在 CSI300 测试区间上定过，CSI800 的图模型都在设计冻结之后才训练；
CSI800 里每天约 500 只不在当日 CSI300 截面中的股票从未进入任何设计决策。看对齐增益（真实图_si − MASTER）
在这些股票上是否仍在，并量化它与 CSI300 部分在时间上的共变：日期相同，所以只能排除「设计过拟合到这 300 只股票」，
不能排除「过拟合到这段时间」。
移植自 内部复核记录（619 天，读 ens_*_csi800_preds.npz）；这里改读统一预测库 preds/。
输入：preds/csi800_{base,graph_gat_si,graph_gat_rand_si}.npz（16 种子逐行预测、标签、日切点、日期、股票）；
      preds/csi300_{base,graph_gat_si,graph_gat_rand_si}.npz（当日 CSI300 截面 = 其 inst/dates；CSI300 模型逐日差值作对照）。
窗口：默认 611 天（2020-07-01..2022-12-30）；619 天（含 06-17..06-30 这 8 个回看补齐日）单独成块对照。
逐日 RankIC = 当日标签非 NaN、且属于该子集的股票上的 Spearman（与 base_model.calc_ic 相同）。
输出：r3_out/subset_output.txt；r3_out/subset_daily.csv（逐日、逐子集的种子平均 RankIC 与差值，619 天全给，in611 标记）。
用法：在 MASTER/ 下 python r3_subset.py"""
import os
import numpy as np, pandas as pd
from scipy import stats

START = '2020-07-01'
OUT = 'r3_out'
TAGS = ('base', 'graph_gat_si', 'graph_gat_rand_si')
os.makedirs(OUT, exist_ok=True)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(s)


def load(U, tag):
    z = np.load('preds/%s_%s.npz' % (U, tag))
    z = {k: z[k] for k in z.files}
    assert list(z['seeds']) == list(range(16)), (U, tag, z['seeds'])
    assert len(z['dates']) == 619 and len(z['cut']) == 620 and z['dates'][8] == START, (U, tag)
    return z


Z8 = {t: load('csi800', t) for t in TAGS}
Z3 = {t: load('csi300', t) for t in TAGS}
for Z in (Z8, Z3):
    r = Z['base']
    for z in Z.values():
        assert np.array_equal(z['cut'], r['cut']) and np.array_equal(z['inst'], r['inst'])
        assert np.array_equal(z['dates'], r['dates']) and np.array_equal(z['labels'], r['labels'], equal_nan=True)
assert np.array_equal(Z8['base']['dates'], Z3['base']['dates'])
DATES = Z8['base']['dates']
W611 = np.arange(619) >= 8
assert W611.sum() == 611 and DATES[W611][0] == START and DATES[W611][-1] == '2022-12-30'

# ---- 当日 CSI300 截面成员（来自 CSI300 预测库的 (日期, 股票)）
cut3, inst3 = Z3['base']['cut'], Z3['base']['inst']
s3 = set(zip(np.repeat(DATES, np.diff(cut3)), inst3))
cut8, inst8 = Z8['base']['cut'], Z8['base']['inst']
d8 = np.repeat(DATES, np.diff(cut8))
in3 = np.fromiter(((d, i) in s3 for d, i in zip(d8, inst8)), bool, len(inst8))
lab8 = Z8['base']['labels'].astype(np.float64)
lab3 = Z3['base']['labels'].astype(np.float64)
nday8 = np.diff(cut8)
n_non = np.add.reduceat((~in3).astype(int), cut8[:-1])
n_non_scored = np.add.reduceat(((~in3) & ~np.isnan(lab8)).astype(int), cut8[:-1])
n_mem = np.add.reduceat(in3.astype(int), cut8[:-1])
n3 = np.diff(cut3)


def daily(pred, lab, cut, mask):
    out = np.empty(len(cut) - 1)
    for k in range(len(cut) - 1):
        a, b = cut[k], cut[k + 1]
        y = lab[a:b]; p = pred[a:b].astype(np.float64); m = (~np.isnan(y)) & mask[a:b]
        out[k] = stats.spearmanr(p, y).correlation if m.all() else stats.spearmanr(p[m], y[m]).correlation
    assert np.isfinite(out).all()
    return out


SUBSETS = (('all CSI800', np.ones(len(lab8), bool)), ('CSI300 members (CSI800 models)', in3),
           ('non-CSI300 (never used in design)', ~in3))
RIC = {}   # (子集, tag) -> [16, 619]
for name, mask in SUBSETS:
    for t in TAGS:
        RIC[name, t] = np.vstack([daily(Z8[t]['preds'][s], lab8, cut8, mask) for s in range(16)])
U3 = 'CSI300 universe (CSI300 models)'
for t in TAGS:
    RIC[U3, t] = np.vstack([daily(Z3[t]['preds'][s], lab3, cut3, np.ones(len(lab3), bool)) for s in range(16)])

# ---- 核对：全体 CSI800 / CSI300 的逐日 RankIC 与预测库逐日文件一致
mx = 0.0
for U, name in (('csi800', 'all CSI800'), ('csi300', U3)):
    for t in TAGS:
        dd = pd.read_csv('preds/%s_%s_daily.csv' % (U, t))
        assert (dd.groupby('seed').size() == 619).all()
        R = np.vstack([dd[dd.seed == s].sort_values('day').RIC.values for s in range(16)])
        mx = max(mx, float(np.abs(R - RIC[name, t]).max()))
assert mx < 1e-8, mx
say('核对：全体股票逐日 RankIC 与 preds/*_daily.csv 最大差 %.1e（< 1e-8）' % mx)
say()


def block(label, w):
    nd = int(w.sum())
    say('=' * 100)
    say('%s：%d 天（%s .. %s）' % (label, nd, DATES[w][0], DATES[w][-1]))
    say('=' * 100)
    say('CSI800 每日股票数均值 %.2f；其中当日属于 CSI300 截面 %.2f（CSI300 每日 %.2f）；非 CSI300 子集 %.2f（标签非 NaN 计分 %.2f）'
        % (nday8[w].mean(), n_mem[w].mean(), n3[w].mean(), n_non[w].mean(), n_non_scored[w].mean()))
    for name in [n for n, _ in SUBSETS] + [U3]:
        B, G, R = (RIC[name, t][:, w] for t in TAGS)
        b, g, r = B.mean(1), G.mean(1), R.mean(1)
        say('== %s' % name)
        say('  MASTER RankIC %.5f ; real_si %.5f ; rand_si %.5f（16 种子均值）' % (b.mean(), g.mean(), r.mean()))
        for lab_, d in (('real_si - MASTER ', g - b), ('rand_si - MASTER ', r - b), ('real_si - rand_si', g - r)):
            say('  %s: mean %+.5f  SD %.5f  %2d/16 >0  t p=%.2g  Wilcoxon p=%.2g'
                % (lab_, d.mean(), d.std(ddof=1), (d > 0).sum(), stats.ttest_1samp(d, 0).pvalue, stats.wilcoxon(d).pvalue))
    yrs = pd.to_datetime(DATES[w]).year
    say('-- 分年（real_si - MASTER，逐种子在该年各日上的均值）')
    for name in ('non-CSI300 (never used in design)', 'CSI300 members (CSI800 models)', 'all CSI800', U3):
        D = (RIC[name, 'graph_gat_si'] - RIC[name, 'base'])[:, w]
        for y in (2020, 2021, 2022):
            m = yrs == y
            ps = D[:, m].mean(1)
            say('  %-36s %d（%3d 天，%s..%s）: mean %+.5f  %2d/16 >0  t p=%.2g'
                % (name, y, m.sum(), DATES[w][m][0], DATES[w][m][-1], ps.mean(), (ps > 0).sum(), stats.ttest_1samp(ps, 0).pvalue))
    say('-- 2020 年的其余两个对比（非 CSI300 子集）')
    m = yrs == 2020
    for lab_, t1, t2 in (('rand_si - MASTER ', 'graph_gat_rand_si', 'base'), ('real_si - rand_si', 'graph_gat_si', 'graph_gat_rand_si')):
        ps = (RIC['non-CSI300 (never used in design)', t1] - RIC['non-CSI300 (never used in design)', t2])[:, w][:, m].mean(1)
        say('  non-CSI300 2020 %s: mean %+.5f  %2d/16 >0  t p=%.2g' % (lab_, ps.mean(), (ps > 0).sum(), stats.ttest_1samp(ps, 0).pvalue))
    say('-- 逐日差值（real_si - MASTER，16 种子平均）的跨日相关')
    dn = (RIC['non-CSI300 (never used in design)', 'graph_gat_si'] - RIC['non-CSI300 (never used in design)', 'base']).mean(0)[w]
    dm = (RIC['CSI300 members (CSI800 models)', 'graph_gat_si'] - RIC['CSI300 members (CSI800 models)', 'base']).mean(0)[w]
    du = (RIC[U3, 'graph_gat_si'] - RIC[U3, 'base']).mean(0)[w]
    say('  非 CSI300 子集 vs CSI300 成员子集（同为 CSI800 模型；p01v2 的口径）: r = %.3f' % np.corrcoef(dn, dm)[0, 1])
    say('  非 CSI300 子集 vs CSI300 股票池（CSI300 模型在 CSI300 上）       : r = %.3f' % np.corrcoef(dn, du)[0, 1])
    say('  CSI300 成员子集（CSI800 模型） vs CSI300 股票池（CSI300 模型）    : r = %.3f' % np.corrcoef(dm, du)[0, 1])
    say()


block('主口径 611 天', W611)
block('对照 619 天（旧口径，仅供脚注 / 核对 p01v2）', np.ones(619, bool))
say('=' * 100)
say('8 个回看补齐日（%s..%s，611 天口径已剔除）上 real_si - MASTER 的种子平均逐日差值：8 天均值 / 最小 / 最大' % (DATES[0], DATES[7]))
for name in [n for n, _ in SUBSETS] + [U3]:
    dd = (RIC[name, 'graph_gat_si'] - RIC[name, 'base']).mean(0)[~W611]
    say('  %-36s %+.5f / %+.5f / %+.5f ；611 天各日的同一量：均值 %+.5f，SD %.5f'
        % (name, dd.mean(), dd.min(), dd.max(), (RIC[name, 'graph_gat_si'] - RIC[name, 'base']).mean(0)[W611].mean(),
           (RIC[name, 'graph_gat_si'] - RIC[name, 'base']).mean(0)[W611].std(ddof=1)))
say()

rows = []
for name in [n for n, _ in SUBSETS] + [U3]:
    B, G, R = (RIC[name, t].mean(0) for t in TAGS)
    rows.append(pd.DataFrame(dict(date=DATES, in611=W611, subset=name, base=B, real_si=G, rand_si=R,
                                  real_minus_base=G - B, rand_minus_base=R - B, real_minus_rand=G - R)))
pd.concat(rows).to_csv(os.path.join(OUT, 'subset_daily.csv'), index=False)
open(os.path.join(OUT, 'subset_output.txt'), 'w', encoding='utf-8').write('\n'.join(LOG) + '\n')
print('写出 r3_out/subset_output.txt、r3_out/subset_daily.csv')
