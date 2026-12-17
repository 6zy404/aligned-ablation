"""第三轮审稿 06c：固定分组是否真的固定 —— 边的跨日保留率与分组内容，611 天复算（只用 CPU，不做推理）。

目的：移植 内部复核记录 下 p06c_edge_persistence.py、p06c_x2.py、p06c_x2_keyseed.py、p06c_x2_overlap.py：
  一、三种图（真实行业图；固定分组 shuffle_mode='fixed'、键 42；逐日置换 shuffle_mode='daily'、种子 42）的边保留率：
      只看两天都在的股票，第 d 天同组的股票对中第 d+lag 天仍同组的比例（lag = 1、5、21、63、252 个交易日）；
      另报邻居集合完全不变的股票占比（lag 1）、相邻两天股票集合不变的占比、集合不变而固定分组仍变化的天数（及是否都伴随改行业）。
      训练期（2008-01-02..2020-03-31，与窗口无关，照报）与测试期都另报股票集合变化中由临时缺席（停牌，20 个交易日内回来）造成的部分。
      测试期按 611 天（2020-07-01..2022-12-30）计。
  二、固定分组用不同键（42 与 1、2、7、123）时的边重合率，以及两个独立逐日置换（种子 42 与 1）之间的重合率；
  三、键 42 固定分组 / 逐日置换的边中同行业边的占比，与随机水平（真实图密度 = 随机置换下的期望）比较；附同上市板块边占比。
  每日股票列表与日期取自训练所用的 DailyBatchSamplerRandom（与模型调用 adj_for 的路径完全一致，日期为 numpy datetime64，
  逐日置换的随机种子依赖 str(date)）；在若干抽样日上把本脚本的分组与 IndustryGraph.adj_for 的邻接矩阵逐元素核对。
输入：data/opensource/{U}_dl_{train,test}.pkl（只取每日股票列表）；industry_raw.csv；preds/{U}_base.npz（核对测试期股票列表）。
窗口：测试期 611 天；末尾另有 619 天对照（只用于核对是否复现核查者 p06c_output.txt / p06c_x2_out.txt 的数字，不入论文）。
输出：r3_out/industry_06c_output.txt；r3_out/industry_06c_persistence.csv（逐日对的保留率明细）。
用法（在 MASTER/ 下）：python r3_industry_06c.py
"""
import os, sys, gc, pickle
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from industry_graph import IndustryGraph, normalize_code
from base_model import DailyBatchSamplerRandom
import r3_industry_common as C

out, say = C.open_out('industry_06c')
REAL = IndustryGraph('industry_raw.csv', level=1, verbose=False)
KEYS = [42, 1, 2, 7, 123]
FIX = {k: IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=k, shuffle_mode='fixed') for k in KEYS}
DAY = {k: IndustryGraph('industry_raw.csv', level=1, verbose=False, shuffle_seed=k, shuffle_mode='daily') for k in (42, 1)}
LAGS = (1, 5, 21, 63, 252)


def sampler_days(U, part):
    """[(date(numpy datetime64，与 sampler.day_dates 相同), insts(np.ndarray))]，按 sampler 的日切分。"""
    with open(os.path.join('data', 'opensource', '%s_dl_%s.pkl' % (U, part)), 'rb') as f:
        dl = pickle.load(f)
    sp = DailyBatchSamplerRandom(dl, shuffle=False)
    days = [(d, np.array([str(x) for x in i])) for d, i in zip(sp.day_dates, sp.day_insts)]
    del sp, dl; gc.collect()
    return days


def enc(labs):
    """标签列表 → int 数组（两位申万代码本身），None → -1。"""
    return np.array([-1 if l is None else int(l) for l in labs], dtype=np.int64)


def build(days, extra=False):
    """每天的 codes 与各图的 int 标签。extra=True 时另算键 1/2/7/123 的固定分组与种子 1 的逐日置换。"""
    res = []
    for d, insts in days:
        codes = tuple(normalize_code(i) for i in insts)
        lab = REAL.industry_of(list(insts), d)
        g = dict(real=enc(lab), fixed=enc(FIX[42]._shuffle_labels(lab, d, codes)), daily=enc(DAY[42]._shuffle_labels(lab, d, codes)))
        if extra:
            for k in KEYS[1:]:
                g['fixed%d' % k] = enc(FIX[k]._shuffle_labels(lab, d, codes))
            g['daily1'] = enc(DAY[1]._shuffle_labels(lab, d, codes))
        res.append(dict(date=pd.Timestamp(d), d64=d, insts=insts, codes=np.array(codes), g=g))
    return res


def npairs(x):
    x = x[x >= 0]
    if not len(x):
        return 0
    _, c = np.unique(x, return_counts=True)
    return int((c * (c - 1) // 2).sum())


def nboth(a, b):
    k = (a >= 0) & (b >= 0)
    if not k.any():
        return 0
    _, c = np.unique(a[k] * 100000 + b[k], return_counts=True)
    return int((c * (c - 1) // 2).sum())


def same_nbr_share(a, b):
    """邻居集合（含自身，限于两天都在的股票）完全相同的股票占比；无标签视为单点组。"""
    n = len(a); idx = np.arange(n)
    a2 = np.where(a >= 0, a, 1000 + idx); b2 = np.where(b >= 0, b, 1000 + idx)
    _, ia, ca = np.unique(a2, return_inverse=True, return_counts=True)
    _, ib, cb = np.unique(b2, return_inverse=True, return_counts=True)
    _, ij, cj = np.unique(a2 * 10 ** 7 + b2, return_inverse=True, return_counts=True)
    return float(((cj[ij] == ca[ia]) & (cj[ij] == cb[ib])).mean())


def spot_check(D, n=6, seed=0):
    """抽样日上：本脚本的固定分组 / 逐日置换标签建出的邻接矩阵 == IndustryGraph.adj_for。"""
    rng = np.random.default_rng(seed)
    for t in rng.choice(len(D), size=min(n, len(D)), replace=False):
        x = D[t]
        for nm, ig in (('fixed', FIX[42]), ('daily', DAY[42])):
            A = ig.adj_for(list(x['insts']), x['d64'], as_tensor=False)
            l = x['g'][nm]
            B = ((l[:, None] == l[None, :]) & (l[:, None] >= 0)).astype(np.float32)
            np.fill_diagonal(B, 0)
            assert (A == B).all(), (nm, x['date'])
    return min(n, len(D))


def persistence(D, U, split):
    rows = []
    for lag in LAGS:
        for t in range(len(D) - lag):
            A, B = D[t], D[t + lag]
            com, ia, ib = np.intersect1d(A['codes'], B['codes'], assume_unique=True, return_indices=True)
            r = dict(universe=U, split=split, lag=lag, date=A['date'], date2=B['date'], nA=len(A['codes']), nB=len(B['codes']),
                     n_common=len(com), n_in=len(B['codes']) - len(com), n_out=len(A['codes']) - len(com))
            r['same_set'] = r['n_in'] == 0 and r['n_out'] == 0
            ra, rb = A['g']['real'][ia], B['g']['real'][ib]
            r['n_reclass'] = int((ra != rb).sum())
            for g in ('real', 'fixed', 'daily'):
                a, b = A['g'][g][ia], B['g'][g][ib]
                Ea = npairs(a); both = nboth(a, b)
                r[g] = both / Ea if Ea else np.nan
                if lag == 1:
                    r[g + '_same_nbr'] = same_nbr_share(a, b)
            rows.append(r)
    return pd.DataFrame(rows)


def q(s):
    s = s.dropna()
    return '%.4f [p5 %.4f p25 %.4f 中位 %.4f 最小 %.4f] n=%d' % (s.mean(), s.quantile(.05), s.quantile(.25), s.median(), s.min(), len(s))


def report(df, D, label, gaps=False):
    d1 = df[df.lag == 1]
    say('\n---- %s：%d 天（%s .. %s），相邻日对 %d ----' % (label, len(D), D[0]['date'].date(), D[-1]['date'].date(), len(d1)))
    say('  股票集合不变的相邻日：%.4f（%d/%d）；每天股票数 均值 %.1f 最少 %d 最多 %d；每天进入 %.2f 只、退出 %.2f 只' % (
        d1.same_set.mean(), d1.same_set.sum(), len(d1), np.mean([len(x['codes']) for x in D]),
        min(len(x['codes']) for x in D), max(len(x['codes']) for x in D), d1.n_in.mean(), d1.n_out.mean()))
    for g, nm in (('real', '真实图'), ('fixed', '固定分组（键 42）'), ('daily', '逐日置换（种子 42）')):
        say('  [%s] 日际边保留率 %s；邻居集合不变的股票占比 %.4f' % (nm, q(d1[g]), d1[g + '_same_nbr'].mean()))
    ss, ch = d1[d1.same_set], d1[~d1.same_set]
    bad = ss[ss.fixed < 1 - 1e-12]
    say('  集合不变的日对 %d：固定分组保留率 == 1 的占比 %.4f；固定分组仍变化的 %d 天，其中伴随改行业的 %d 天，不伴随改行业的 %d 天' % (
        len(ss), (ss.fixed >= 1 - 1e-12).mean() if len(ss) else np.nan, len(bad), (bad.n_reclass > 0).sum(), (bad.n_reclass == 0).sum()))
    if len(bad):
        say('    这些天固定分组保留率 %s；日期 %s' % (q(bad.fixed), [str(x.date()) for x in bad.date.head(12)]))
    if len(ch):
        say('  集合变化的日对 %d：固定分组保留率 %s；真实图 %s' % (len(ch), q(ch.fixed), q(ch.real)))
        one = ch[(ch.n_in == 1) & (ch.n_out == 1)]
        if len(one):
            say('    恰好一进一出（%d 对）：固定分组保留率均值 %.4f，邻居不变占比 %.4f；真实图 %.4f / %.4f' % (
                len(one), one.fixed.mean(), one.fixed_same_nbr.mean(), one.real.mean(), one.real_same_nbr.mean()))
    for lag in LAGS[1:]:
        dl_ = df[df.lag == lag]
        if len(dl_):
            say('  间隔 %3d 日（%4d 对）：真实图 %.4f（p5 %.4f）｜固定分组 %.4f（p5 %.4f）｜逐日置换 %.4f｜集合不变占比 %.4f' % (
                lag, len(dl_), dl_.real.mean(), dl_.real.quantile(.05), dl_.fixed.mean(), dl_.fixed.quantile(.05), dl_.daily.mean(), dl_.same_set.mean()))
    if gaps:
        sets = [set(x['codes']) for x in D]
        short = lasting = only_gap = changed = 0
        for t in range(len(sets) - 1):
            outs, ins = sets[t] - sets[t + 1], sets[t + 1] - sets[t]
            back = [any(c in sets[k] for k in range(t + 2, min(len(sets), t + 22))) for c in outs]
            short += sum(back); lasting += len(back) - sum(back)
            if outs or ins:
                changed += 1
                only_gap += all(back) and all(any(c in sets[k] for k in range(max(0, t - 20), t)) for c in ins)
        say('  临时缺席：退出后 20 个交易日内回来的 %d 次，未回来的 %d 次，占比 %.3f；集合变化的 %d 个日对中，只由临时缺席造成的 %d 个（%.3f）' % (
            short, lasting, short / max(1, short + lasting), changed, only_gap, only_gap / max(1, changed)))
        yr = d1.date.dt.year
        for y, g in d1.groupby(yr):
            say('    %d：集合不变 %.3f  固定分组日际保留率 %.4f  每天进入 %.2f 只' % (y, g.same_set.mean(), g.fixed.mean(), g.n_in.mean()))


def board(c):
    return int(c[:3]) if c[:3] in ('300', '688', '002') else int(c[:2])


def content(D, label, extra=True, step=1):
    """分组内容：同行业边占比、同板块边占比、不同键 / 不同置换之间的边重合率（按天平均）。"""
    acc = {}
    for t in range(0, len(D), step):
        x = D[t]; g = x['g']; real = g['real']
        n = int((real >= 0).sum())
        acc.setdefault('真实图密度（= 随机置换下同行业边占比的期望）', []).append(npairs(real) / (n * (n - 1) / 2))
        for nm in ('fixed', 'daily'):
            acc.setdefault('同行业边占比 %s' % {'fixed': '固定分组键42', 'daily': '逐日置换种子42'}[nm], []).append(nboth(g[nm], real) / npairs(g[nm]))
        bd = np.array([board(c) for c in x['codes']])
        for nm, l in (('固定分组键42', g['fixed']), ('逐日置换种子42', g['daily']), ('真实图', real)):
            acc.setdefault('同板块边占比 %s' % nm, []).append(nboth(l, bd) / npairs(l))
        if extra:
            P42 = npairs(g['fixed'])
            for k in KEYS[1:]:
                acc.setdefault('边重合率 固定键42 vs 固定键%d' % k, []).append(nboth(g['fixed'], g['fixed%d' % k]) / P42)
            acc.setdefault('边重合率 固定键42 vs 逐日置换42', []).append(nboth(g['fixed'], g['daily']) / P42)
            acc.setdefault('边重合率 逐日置换42 vs 逐日置换1', []).append(nboth(g['daily'], g['daily1']) / npairs(g['daily']))
    say('\n---- %s（%d 天%s，按天平均）----' % (label, len(range(0, len(D), step)), '' if step == 1 else '，每 %d 天取 1 天' % step))
    for k, v in acc.items():
        say('  %-44s %.4f（最小 %.4f 最大 %.4f）' % (k, np.mean(v), np.min(v), np.max(v)))


allres = []
for U in ('csi300', 'csi800'):
    say('\n==================== %s ====================' % U)
    # ---------------- 测试期：sampler 的逐日股票与 preds 库核对，再切 611 天
    te = build(sampler_days(U, 'test'), extra=True)
    S = np.load(os.path.join('preds', '%s_base.npz' % U))
    assert len(te) == C.N619 and [str(x['date'].date()) for x in te] == list(S['dates'])
    for t, x in enumerate(te):
        assert np.array_equal(x['insts'], S['inst'][S['cut'][t]:S['cut'][t + 1]]), (U, t)
    i0 = [str(x['date'].date()) for x in te].index(C.START)
    te611 = te[i0:]
    assert len(te611) == C.N611 and str(te611[0]['date'].date()) == C.START and str(te611[-1]['date'].date()) == C.END
    say('测试期 sampler 逐日股票列表与 preds/%s_base.npz 逐日一致（619 天）；611 天自 %s 起' % (U, C.START))
    say('抽样核对（测试期）：%d 天的固定分组与逐日置换邻接矩阵与 IndustryGraph.adj_for 逐元素一致' % spot_check(te611))
    df_te = persistence(te611, U, 'test611')
    report(df_te, te611, '%s 测试期 611 天' % U, gaps=True)
    content(te611, '%s 测试期 611 天：分组内容与不同键的重合' % U)
    allres.append(df_te)
    # ---------------- 训练期（与窗口无关，照报）
    tr = build(sampler_days(U, 'train'))
    say('\n抽样核对（训练期）：%d 天的固定分组与逐日置换邻接矩阵与 IndustryGraph.adj_for 逐元素一致' % spot_check(tr))
    df_tr = persistence(tr, U, 'train')
    report(df_tr, tr, '%s 训练期（与窗口无关）' % U, gaps=True)
    content(tr, '%s 训练期：分组内容（与窗口无关）' % U, extra=False)
    allres.append(df_tr)
    del tr; gc.collect()
    # ---------------- 619 天对照
    say('\n##### %s 619 天对照（2020-06-17 起；只用于核对是否复现核查者 p06c_output.txt / p06c_x2_out.txt，不入论文） #####' % U)
    df_619 = persistence(te, U, 'test619')
    report(df_619, te, '%s 测试期 619 天' % U)
    content(te, '%s 测试期 619 天（同核查者 p06c_x2_keyseed.py 每 10 天取 1 天）' % U, step=10)
    content(te, '%s 测试期 619 天（全部天）' % U)
    del te, te611; gc.collect()
pd.concat(allres).to_csv(os.path.join(C.OUTDIR, 'industry_06c_persistence.csv'), index=False)
out.close()
