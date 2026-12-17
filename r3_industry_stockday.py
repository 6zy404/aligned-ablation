"""台账 #74 申万行业历史的时间字段与股票日覆盖（2026-10-12 新增；第五轮 SPEC5 3.7，计算机类期刊复核报告 C5）。只用 CPU，只读输入。

#60（r3_industry_avail.py）只给记录层面的统计；本脚本补股票日层面，并说明更新戳为何不能给内容定时：
(1) 快照：industry_raw.csv 与 fetch_industry.py 的修改时间与 sha256（单一快照，经 fetch_industry.py 抓取），w611/ 副本是否相同。
(2) 记录层面：2014-02-21 与 2021-07-30 两个批次的记录数及更新年份分布；全部记录中更新戳最集中的 10 个日子（条数、占比、累计占比）；
    与 #60 核对：计入日期落在 611 天测试窗口的记录数及其中更新晚于计入一年以上的条数。
(3) 股票日层面（611 天测试窗口，股票集合取 preds/{U}_base.npz，即模型每天实际打分的股票）：对每个（日, 股票）按
    计入日期 <= 当天 取最后一条记录（merge_asof backward，与 IndustryGraph.industry_of 逐股票日核对一级标签，须 0 不一致），
    报告：所用记录的类别（2014 批次 / 2021 批次 / 该股首条 / 其他个股记录）占比；所用记录最后修改晚于使用当天的占比；
    更新戳晚于计入日期一年以上（> 365 天）的占比；非批次、非首条、改变一级行业且最后修改晚于当天的占比；
    另附以 max(计入日期, 数据库首次载入日) 起算晚一年以上的个股一级重分类占比（复核底稿 c5_refine 的口径）。
(4) 抽查样例：非批次、改变一级行业、更新戳比 max(计入日期, 数据库首次载入日) 晚一年以上、且在测试期被使用的个股记录
    （复核底稿 c5d 的口径），供作者对照上市公司公告核对：CSI300 全部打印（并断言底稿 c5d 列出的 10 条都在其中），
    CSI800 打印按所管股票日数排序的前 10 条；两个股票池的全部样例写入 CSV。
输入：industry_raw.csv（列：股票代码、计入日期、行业代码、更新日期）；preds/{csi300,csi800}_base.npz（dates、cut、inst）；industry_graph.py。
输出：r3_out/industry_stockday_output.txt（每次运行重写）、r3_out/industry_stockday_samples.csv。
用法（在 MASTER/ 下；脚本先切到自身所在目录）：PYTHONIOENCODING=utf-8 python r3_industry_stockday.py
"""
import datetime, hashlib, os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from industry_graph import IndustryGraph, normalize_code

OUTD = os.path.join(ROOT, 'r3_out')
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'industry_stockday_output.txt'), 'w', encoding='utf-8')


def say(s=''):
    print(s, flush=True)
    out.write(s + '\n'); out.flush()


START, END = '2020-07-01', '2022-12-30'
B14, B21 = pd.Timestamp('2014-02-21'), pd.Timestamp('2021-07-30')
N_DAYS = {'csi300': 611, 'csi800': 611}
# 复核底稿 c5d 打印的 CSI300 前 10 条样例（股票, 计入日期），用来核对本脚本的样例集合
C5D = [('000100', '2019-04-22'), ('600482', '2019-07-09'), ('002558', '2017-05-22'), ('600438', '2019-05-10'),
       ('600346', '2017-06-29'), ('600233', '2016-01-01'), ('600061', '2018-06-19'), ('300413', '2019-07-24'),
       ('002602', '2017-06-29'), ('002607', '2019-05-13')]


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def pct(x):
    return 100.0 * float(np.mean(x))


# ---------------------------------------------------------------- (1) 快照
say('=' * 100)
say('(1) 快照')
say('=' * 100)
for p in ('industry_raw.csv', 'fetch_industry.py', 'w611/industry_raw.csv'):
    st = os.stat(p)
    say('  %-26s 修改时间 %s  %9s B  sha256 %s' % (p, datetime.datetime.fromtimestamp(st.st_mtime).strftime('%Y-%m-%d %H:%M:%S'),
                                                 format(st.st_size, ','), sha256(p)))
assert sha256('industry_raw.csv') == sha256('w611/industry_raw.csv')
say('  w611/industry_raw.csv 与 MASTER/industry_raw.csv 逐字节相同')

raw = pd.read_csv('industry_raw.csv', dtype=str, encoding='utf-8-sig')
raw.columns = [c.strip().lstrip('\ufeff') for c in raw.columns]
assert list(raw.columns) == ['股票代码', '计入日期', '行业代码', '更新日期'], raw.columns
assert raw.notna().all().all()
raw['sym'] = raw['股票代码'].map(normalize_code)
raw['inc'] = pd.to_datetime(raw['计入日期']); raw['upd'] = pd.to_datetime(raw['更新日期'])
raw['code'] = raw['行业代码'].str.strip()
raw['l1'] = raw.code.str[:2]
raw['lag'] = (raw.upd - raw.inc).dt.total_seconds() / 86400.0
assert not raw.duplicated(['sym', 'inc']).any()
raw = raw.sort_values(['sym', 'inc'], kind='stable').reset_index(drop=True)
raw['prev_code'] = raw.groupby('sym')['code'].shift(1)
raw['prev_l1'] = raw.prev_code.str[:2]
raw['first'] = raw.prev_l1.isna()
raw['chg'] = ~raw['first'] & (raw.prev_l1 != raw.l1)
raw['kind'] = np.select([raw.inc == B14, raw.inc == B21, raw['first']], ['batch2014', 'batch2021', 'first_record'], 'other')
DB0 = raw.upd.min()
raw['late'] = raw.lag > 365
raw['late_eff'] = (raw.upd - raw.inc.clip(lower=DB0)).dt.total_seconds() / 86400.0 > 365
say('  共 %d 条记录、%d 只股票；计入日期 %s..%s；更新日期 %s..%s；最早的更新戳 %s（数据库首次载入）' % (
    len(raw), raw.sym.nunique(), raw.inc.min().date(), raw.inc.max().date(), raw.upd.min(), raw.upd.max(), DB0))

# ---------------------------------------------------------------- (2) 记录层面
say('\n' + '=' * 100)
say('(2) 记录层面：批次与更新戳')
say('=' * 100)
for nm, b in (('2014-02-21', B14), ('2021-07-30', B21)):
    s = raw[raw.inc == b]                                         # 批次 = 计入日期恰为当天 00:00（与 IndustryGraph 的取值无关，只用于分类）
    yc = s.upd.dt.year.value_counts().sort_index()
    say('  %s 批次：%d 条记录；更新年份分布 %s' % (nm, len(s), ', '.join('%d: %d' % (k, v) for k, v in yc.items())))
    odd = raw[(raw.inc.dt.normalize() == b) & (raw.inc != b)]
    for _, r in odd.iterrows():
        say('    另有同日带时分的记录（不计入批次）：%s 计入 %s 代码 %s 更新 %s' % (r.sym, r.inc, r.code, r.upd))
    top = s.upd.dt.normalize().value_counts().head(5)
    say('    更新最集中的 5 天：' + ', '.join('%s %d' % (k.date(), v) for k, v in top.items()))
n14 = (raw.inc == B14).sum(); y14 = raw[raw.inc == B14].upd.dt.year
say('  → 2014-02-21 批次 %d 条全部带 %s 年的更新戳' % (n14, '/'.join(str(y) for y in sorted(y14.unique()))))
vc = raw.upd.dt.normalize().value_counts()
say('  全部 %d 条记录中更新戳最集中的 10 天（条数，占全部记录，累计）：' % len(raw))
cum = 0
for k, v in vc.head(10).items():
    cum += v
    say('    %s  %5d  %5.1f%%  累计 %5.1f%%' % (k.date(), v, 100.0 * v / len(raw), 100.0 * cum / len(raw)))
say('  更新戳落在这 10 天的记录合计 %d 条，占 %.1f%%；不同的更新日共 %d 个' % (cum, 100.0 * cum / len(raw), len(vc)))
w = raw[(raw.inc >= pd.Timestamp(START)) & (raw.inc <= pd.Timestamp(END))]
say('  与 #60 核对：计入日期在 %s..%s 的记录 %d 条，其中更新晚于计入一年以上 %d 条（%.1f%%）' % (
    START, END, len(w), w.late.sum(), 100.0 * w.late.mean()))
assert len(w) == 4607 and w.late.sum() == 2505, (len(w), w.late.sum())

# ---------------------------------------------------------------- (3) 股票日层面
say('\n' + '=' * 100)
say('(3) 股票日层面（611 天测试窗口 %s..%s）' % (START, END))
say('=' * 100)
ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)
R = raw[['sym', 'inc', 'upd', 'code', 'prev_code', 'l1', 'kind', 'chg', 'first', 'late', 'late_eff', 'lag']].sort_values('inc')
SAMPLES = []
for U in ('csi300', 'csi800'):
    z = np.load(os.path.join('preds', '%s_base.npz' % U))
    dates, cut, inst = z['dates'], z['cut'], z['inst']
    i0 = int(np.searchsorted(dates, START))
    assert dates[i0] == START and len(dates) - i0 == N_DAYS[U] and dates[-1] == END, (U, i0, len(dates))
    day = np.repeat(np.arange(len(dates)), np.diff(cut))
    sd = pd.DataFrame({'t': day, 'sym': [normalize_code(str(x)) for x in inst]})
    sd = sd[sd.t >= i0].copy()
    sd['row'] = np.arange(len(sd))
    sd['ts'] = pd.to_datetime(pd.Series(dates).iloc[sd.t].to_numpy())
    m = pd.merge_asof(sd.sort_values('ts'), R, left_on='ts', right_on='inc', by='sym', direction='backward')
    m = m.sort_values('row').reset_index(drop=True)
    assert m.inc.notna().all(), '有股票日查不到行业记录'
    # 与 IndustryGraph.industry_of（模型实际调用的查表）逐股票日核对一级标签
    ref = []
    for t in range(i0, len(dates)):
        ref += ig.industry_of([str(x) for x in inst[int(cut[t]):int(cut[t + 1])]], str(dates[t]))
    mism = int((np.array(ref, dtype=object) != m.l1.to_numpy(dtype=object)).sum())
    assert mism == 0, (U, mism)
    n = len(m)
    after = (m.upd > m.ts).to_numpy()
    inw = ((m.inc >= pd.Timestamp(START)) & (m.inc <= pd.Timestamp(END))).to_numpy()
    say('\n---- %s：%d 个股票日（%d 天），全部查到行业；与 IndustryGraph.industry_of 的一级标签不一致 %d 个' % (U, n, N_DAYS[U], mism))
    say('  所用记录的类别（占全部股票日）| 其中最后修改晚于使用当天 | 其中且改变一级行业（对该股前一条记录）')
    for k in ('batch2014', 'batch2021', 'first_record', 'other'):
        s = (m.kind == k).to_numpy()
        say('    %-12s %5.1f%% | %5.1f%% | %5.2f%%' % (k, pct(s), pct(s & after), pct(s & after & m.chg.to_numpy())))
    say('  2021-07-30 批次所管股票日：%.1f%%（该批次记录相对前一条改变一级行业的占这些股票日的 %.1f%%）' % (
        pct(m.kind == 'batch2021'), pct(m[m.kind == 'batch2021'].chg)))
    say('  所用记录最后修改晚于使用当天：%.1f%%' % pct(after))
    say('  所用记录的更新戳晚于计入日期一年以上（> 365 天）：%.1f%%' % pct(m.late))
    say('    以 max(计入日期, %s) 起算晚一年以上：%.1f%%' % (DB0.date(), pct(m.late_eff)))
    oth_chg = ((m.kind == 'other') & m.chg).to_numpy()
    say('  非批次、非首条且改变一级行业的个股记录所管股票日：%.2f%%；其中最后修改晚于当天 %.2f%%' % (pct(oth_chg), pct(oth_chg & after)))
    sus = oth_chg & m.late_eff.to_numpy()
    say('    以 max(计入日期, 数据库首次载入日) 起算晚一年以上的：%.2f%%，其中计入日期在测试窗口内 %.2f%%' % (pct(sus), pct(sus & inw)))
    say('  所用记录计入日期在测试窗口内：%.1f%%（其中更新晚于计入一年以上 %.1f%%）' % (pct(inw), pct(m.late.to_numpy()[inw])))
    # (4) 抽查样例（底稿 c5d 口径：非批次、前一条存在且一级行业不同、late_eff）
    sel = m[(m.kind != 'batch2014') & (m.kind != 'batch2021') & m.prev_code.notna() & m.chg & m.late_eff]
    g = (sel.groupby(['sym', 'inc', 'upd', 'prev_code', 'code']).size().reset_index(name='stock_days')
         .sort_values(['stock_days', 'sym'], ascending=[False, True]))
    g.insert(0, 'universe', U)
    SAMPLES.append(g)
    k = len(g) if U == 'csi300' else 10
    say('  抽查样例（非批次个股一级重分类，更新戳比 max(计入日期, 数据库首次载入日) 晚一年以上，按所管测试股票日排序；共 %d 条，%s）：' % (
        len(g), '全部列出' if k == len(g) else '前 %d 条，其余见 CSV' % k))
    if U == 'csi300':
        miss = sorted(set(C5D) - set(zip(g.sym, g.inc.dt.strftime('%Y-%m-%d'))))
        assert not miss, ('底稿 c5d 的样例不在本脚本的 CSI300 样例中', miss)
        say('    （底稿 c5d 列出的 10 条 %s 都在其中）' % '、'.join(s for s, _ in C5D))
    say('    股票    计入日期     更新日期              前一条代码 → 本条代码  股票日')
    for _, r in g.head(k).iterrows():
        say('    %s  %s  %s  %s → %s  %4d' % (r.sym, r.inc.strftime('%Y-%m-%d'), r.upd.strftime('%Y-%m-%d %H:%M'),
                                            r.prev_code, r.code, r.stock_days))

pd.concat(SAMPLES).to_csv(os.path.join(OUTD, 'industry_stockday_samples.csv'), index=False, encoding='utf-8-sig')
say('\n输出：r3_out/industry_stockday_output.txt、r3_out/industry_stockday_samples.csv')
out.close()
