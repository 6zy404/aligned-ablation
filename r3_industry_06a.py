"""第三轮审稿 06a：行业指示分支（base_ind_si）与 2021-07-30 申万行业分类切换 —— 611 天复算（只用 CPU，不做推理）。

目的：把 内部复核记录 下核查者的脚本移植到 611 天窗口：
  p06a_label_coverage.py  词表构成（三个申万版本共多少个一级代码）、测试期出现而训练期从未出现的代码、它们在切换前/后
                          测试股票日中的占比；
  p06c_ind_prepost.py     只取 V0 对比（指示分支 − MASTER，按种子配对）的全期 / 切换前 / 切换后与按年拆分；
                          V1（未训练行置零）、V4（冻结旧码）需要 GPU 推理，不在本脚本；
  p06x_quarters.py        10 个完整季度（种子均值、为正种子数）、逐日 HAC（lag 5、20）、跨种子逐日差的两两相关、
                          单种子逐日 HAC 的显著个数、以季度为样本的 t 检验；
  p06x_verify.py          非推理部分（与 daily_ic 核对、切换前只取 2021 年等拆分）。
  另附 SUB：两组都只在训练期见过标签的股票上算 RankIC（预测不变，只改参与打分的股票，CPU 可算）。
输入：preds/{U}_base.npz、preds/{U}_base_ind_si.npz 及 *_daily.csv；industry_raw.csv；
      data/opensource/{U}_dl_train.pkl（只取每日股票列表，用来确定训练期出现过的标签）；
      w611/backup_server/results_{csi300,csi800}/base_*.csv 与 results_X{300,800}/base_ind_si_*.csv（611 天 RankIC，核对用）。
窗口：611 天（2020-07-01..2022-12-30）。切换前 = 2020-07-01..2021-07-29，切换后 = 2021-07-30..2022-12-30；
      10 个完整季度 2020Q3..2022Q4。末尾另有一段 619 天（2020-06-17 起）的对照，只用于核对移植是否复现核查者的数字，不入论文。
输出：r3_out/industry_06a_output.txt；r3_out/industry_06a_daily_{csi300,csi800}.csv（611 天逐种子逐日 RankIC 与差值）。
用法（在 MASTER/ 下）：python r3_industry_06a.py
"""
import os, sys, collections
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from industry_graph import IndustryGraph
import r3_industry_common as C

out, say = C.open_out('industry_06a')
ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)
SW, ST = C.SWITCH, C.START

# ============================================================ 词表构成（与窗口无关）
say('==================== 词表构成（与窗口无关） ====================')
say('行业指示分支词表 n_industries = %d（industry_graph.py:126 用整张历史表建词表），embedding 参数 (n+1)*256+1 = %d'
    % (ig.n_industries, (ig.n_industries + 1) * 256 + 1))
say('词表代码：%s' % ' '.join(sorted(ig.vocab)))
T = ig.table
VER = (('2014 版以前（计入日期 < 2014-02-21）', T.start_date < '2014-02-21'),
       ('2014 版（2014-02-21 ≤ 计入日期 < 2021-07-30）', (T.start_date >= '2014-02-21') & (T.start_date < SW)),
       ('2021 版（计入日期 ≥ 2021-07-30）', T.start_date >= SW))
for nm, m in VER:
    cs = sorted(T[m].industry.unique())
    say('  记录所用代码 %-40s %2d 个：%s' % (nm, len(cs), ' '.join(cs)))
inforce = {}
for d in ('2014-02-20', '2021-07-29', '2022-12-30'):
    sub = T[T.start_date <= pd.Timestamp(d)]
    inforce[d] = set(sub.groupby('symbol')['industry'].last())
    say('  %s 当天生效的代码 %2d 个：%s' % (d, len(inforce[d]), ' '.join(sorted(inforce[d]))))
un = set().union(*inforce.values())
say('  三个时点生效代码的并集 %d 个；词表中不在任何时点生效的：%s' % (len(un), sorted(set(ig.vocab) - un)))
new21 = sorted(set(T[T.start_date >= SW].industry) - set(T[T.start_date < SW].industry))
say('  2021-07-30 才首次出现的代码：%s（共 %d 条记录，最早计入日期 %s）' % (
    new21, int(T.industry.isin(new21).sum()), T[T.industry.isin(new21)].start_date.min().date()))


def summ_line(nm, d, mask, wil=False):
    a = d[:, mask].mean(1)
    say('  %-34s 天数 %3d  %s' % (nm, int(mask.sum()), C.seed_stat(a, wil)))
    return a


def contrast_block(U, dd, dates, n_unseen_day, label):
    """dd: [16, ndays] 指示分支 − MASTER 的逐日 RankIC 差；dates: ndays 个 'YYYY-MM-DD'。"""
    dts = np.asarray(dates)
    pre, post = dts < SW, dts >= SW
    say('\n--- %s %s：指示分支 − MASTER（按种子配对，n=16；种子层面 t 检验）---' % (U, label))
    summ_line('全期', dd, np.ones(len(dts), bool), wil=True)
    summ_line('切换前（< 2021-07-30）', dd, pre)
    summ_line('切换后（≥ 2021-07-30）', dd, post)
    summ_line('切换前只取 2021 年', dd, pre & (dts >= '2021-01-01'))
    yr = np.array([x[:4] for x in dts])
    for y in sorted(set(yr)):
        summ_line('年 %s' % y, dd, yr == y)
    summ_line('2021 切换前', dd, (yr == '2021') & pre)
    summ_line('2021 切换后', dd, (yr == '2021') & post)
    q = pd.PeriodIndex(pd.to_datetime(dts), freq='Q').astype(str).to_numpy()
    say('  按季度（种子均值，为正种子数）：')
    for qq in sorted(set(q)):
        m = q == qq
        a = dd[:, m].mean(1)
        say('    %s 天数 %3d  未训练标签股票/日 %5.1f  %+.5f  >0 %2d/16' % (qq, m.sum(), n_unseen_day[m].mean(), a.mean(), (a > 0).sum()))
    x = dd.mean(0)
    say('  种子平均后的逐日差（逐日 HAC，正态近似）：')
    for nm, m in (('全期', np.ones(len(dts), bool)), ('切换前', pre), ('切换后', post)):
        say('    %-6s 天数 %3d  均值 %+.5f  HAC lag5 p=%#.2g  lag20 p=%#.2g' % (nm, m.sum(), x[m].mean(), C.hac_p(x[m], 5), C.hac_p(x[m], 20)))
    say('    切换前 vs 切换后 逐日差 Welch p=%#.2g（逐日独立的近似，仅描述）' % stats.ttest_ind(x[pre], x[post], equal_var=False).pvalue)
    c = np.corrcoef(dd); off = c[~np.eye(16, dtype=bool)]
    say('  16 个种子逐日差的两两相关：均值 %.3f（最小 %.3f，最大 %.3f）' % (off.mean(), off.min(), off.max()))
    for L in (5, 20):
        ps = np.array([C.hac_p(dd[s], L) for s in range(16)])
        say('  单种子逐日 HAC lag%-2d：p<0.05 的种子 %2d/16（其中差为负 %d）；p 最小 %#.2g 中位 %#.2g 最大 %#.2g' % (
            L, (ps < 0.05).sum(), ((ps < 0.05) & (dd.mean(1) < 0)).sum(), ps.min(), np.median(ps), ps.max()))
    full_q = [qq for qq in sorted(set(q)) if (q == qq).sum() >= 50]
    qm = np.array([x[q == qq].mean() for qq in full_q])
    say('  以季度为样本（%d 个完整季度 %s..%s，种子平均逐日差的季度均值）：均值 %+.5f  SD %.5f  t p=%#.2g  为负 %d/%d' % (
        len(qm), full_q[0], full_q[-1], qm.mean(), qm.std(ddof=1), stats.ttest_1samp(qm, 0).pvalue, (qm < 0).sum(), len(qm)))
    return q


REC = {'base': 'w611/backup_server/results_%s/base_%d.csv', 'base_ind_si': 'w611/backup_server/results_X%s/base_ind_si_%d.csv'}
for U in ('csi300', 'csi800'):
    say('\n==================== %s ====================' % U)
    S = C.load_store(U, ['base', 'base_ind_si'])
    i0, dates, cut, day, y, inst = S['i0'], S['dates'], S['cut'], S['day'], S['labels'], S['inst']
    lab = C.day_labels(ig, inst, dates, cut)
    rdate = dates[day]
    # ---------------- 训练期出现过的标签（训练 loader 的逐日股票，按计入日期取标签）
    tr_cnt, tr_rng, tr_sd, tr_miss = collections.Counter(), {}, 0, 0
    tr_days = C.loader_days(U, 'train')
    for dt, insts in tr_days:
        ls = ig.industry_of(insts, dt)
        tr_sd += len(ls)
        for l in ls:
            if l is None:
                tr_miss += 1; continue
            tr_cnt[l] += 1
            a, b = tr_rng.get(l, (dt, dt)); tr_rng[l] = (min(a, dt), max(b, dt))
    say('训练期 %s..%s  %d 天  股票日 %d  无标签股票日 %d  出现过的标签 %d 个' % (
        tr_days[0][0].date(), tr_days[-1][0].date(), len(tr_days), tr_sd, tr_miss, len(tr_cnt)))
    del tr_days
    w = rdate >= ST
    te_set = set(l for l in lab[w] if l is not None)
    unseen = sorted(te_set - set(tr_cnt))
    say('测试期（611 天）%s..%s  股票日 %d  无标签股票日 %d  出现的标签 %d 个' % (
        dates[i0], dates[-1], int(w.sum()), int(sum(l is None for l in lab[w])), len(te_set)))
    say('测试期出现、训练期从未出现的标签：%s' % unseen)
    labs = lab.astype(str)          # None -> 'None'
    is_un = np.isin(labs, unseen)
    for nm, m in (('测试全期（611 天）', w), ('切换前 2020-07-01..2021-07-29', w & (rdate < SW)), ('切换后 2021-07-30..2022-12-30', rdate >= SW)):
        nd = len(set(rdate[m]))
        say('  %-30s 天数 %3d  股票日 %6d  未训练标签股票日 %5d（%.2f%%）  每天平均 %.1f 只' % (
            nm, nd, m.sum(), (is_un & m).sum(), 100 * (is_un & m).sum() / m.sum(), (is_un & m).sum() / nd))
    post = rdate >= SW
    for l in unseen:
        m = post & (labs == l)
        say('    标签 %s：切换后股票日 %d，不同股票 %d 只，每天 %.1f 只，例 %s' % (
            l, m.sum(), len(set(inst[m])), m.sum() / len(set(rdate[post])), sorted(set(inst[m]))[:6]))
    say('  各标签训练期股票日（训练期内出现的日期范围）与测试期切换前 / 切换后股票日（611 天）：')
    for l in sorted(set(tr_cnt) | te_set):
        a, b = tr_rng.get(l, (None, None))
        say('    %s  训练 %7d  [%s .. %s]  测试切换前 %6d  切换后 %6d' % (
            l, tr_cnt.get(l, 0), a.date() if a is not None else '-', b.date() if b is not None else '-',
            (w & (rdate < SW) & (labs == l)).sum(), (post & (labs == l)).sum()))

    # ---------------- 逐日 RankIC（619 天全算，窗口在汇总时切）
    ctx = C.RicCtx(y, day, C.N619)
    R = {t: np.array([ctx.ric(S['P'][t][s]) for s in range(16)]) for t in S['P']}
    ctx_sub = C.RicCtx(y, day, C.N619, mask=~is_un)
    RS = {t: np.array([ctx_sub.ric(S['P'][t][s]) for s in range(16)]) for t in S['P']}
    mx = 0.0
    for t in S['P']:
        dc = pd.read_csv('preds/%s_%s_daily.csv' % (U, t)).sort_values(['seed', 'day'])
        mx = max(mx, np.abs(dc.RIC.to_numpy().reshape(16, C.N619) - R[t]).max())
    say('核对：逐日 RankIC 与 preds/*_daily.csv 最大差 %.1e' % mx)
    assert mx < 1e-9
    mr = 0.0
    for t in S['P']:
        for s in range(16):
            rec = float(pd.read_csv(REC[t] % (U[3:] if t != 'base' else U, s)).RankIC.iloc[0])
            mr = max(mr, abs(R[t][s, i0:].mean() - rec))
    say('核对：611 天均值与 w611/backup_server 结果文件 RankIC 最大差 %.1e' % mr)
    assert mr < 1e-6
    n_un_day = np.bincount(day, is_un.astype(float), C.N619)
    dd = R['base_ind_si'] - R['base']
    say('611 天均值：MASTER %.5f，指示分支 %.5f' % (R['base'][:, i0:].mean(), R['base_ind_si'][:, i0:].mean()))
    contrast_block(U, dd[:, i0:], dates[i0:], n_un_day[i0:], '611 天')
    say('\n--- %s 611 天 SUB：两组都只在训练期见过标签的股票上算 RankIC（预测不变；切换前与 V0 相同）---' % U)
    ds = RS['base_ind_si'] - RS['base']
    d6 = dates[i0:]
    summ_line('SUB 全期', ds[:, i0:], np.ones(C.N611, bool))
    summ_line('SUB 切换前', ds[:, i0:], d6 < SW)
    summ_line('SUB 切换后', ds[:, i0:], d6 >= SW)
    pd.DataFrame({'seed': np.repeat(np.arange(16), C.N611), 'day': np.tile(np.arange(C.N611), 16),
                  'date': np.tile(d6, 16), 'n_unseen': np.tile(n_un_day[i0:], 16).astype(int),
                  'base': R['base'][:, i0:].ravel(), 'ind': R['base_ind_si'][:, i0:].ravel(), 'diff': dd[:, i0:].ravel(),
                  'base_sub': RS['base'][:, i0:].ravel(), 'ind_sub': RS['base_ind_si'][:, i0:].ravel()}
                 ).to_csv(os.path.join(C.OUTDIR, 'industry_06a_daily_%s.csv' % U), index=False)
    # ---------------- 619 天对照（只用于核对移植，不入论文）
    say('\n##### %s 619 天对照（2020-06-17 起；只用于核对是否复现核查者 p06c/p06x 的数字，不入论文） #####' % U)
    contrast_block(U, dd, dates, n_un_day, '619 天')
out.close()
