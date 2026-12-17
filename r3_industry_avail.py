"""第三轮审稿 08（MISSED 一条）：行业分类数据的“可得时间” —— industry_raw.csv 是事后修订过的快照（只用 CPU）。

目的：量化 industry_raw.csv 中“计入日期”（分类生效日，模型按它做时点对齐）与“更新日期”（该条记录在数据源中最后
      修改的时间）之间的间隔。论文 sec_setup.tex:45 写 'Classifications are taken point in time'，而更新日期远晚于计入日期，
      说明拿到的是事后修订过的快照：按快照中记录的生效日取值，当时的公告 / 可得日未知。
      统计：计入日期落在 2020-07-01..2022-12-30（611 天测试窗口）的记录中，更新日期比计入日期晚一年以上（> 365 天）的占比、
      间隔天数的中位数与分位数；2021-07-30（申万 2021 版生效日）那一批记录中，次日（2021-07-31）更新的条数。
      与模型窗口无关，只有日期过滤取 611 天窗口的起止日；另附按 2020-07 至 2022-12 整月口径（与核查者口径一致）的同一组数字。
输入：industry_raw.csv（列：股票代码、计入日期、行业代码、更新日期）。
输出：r3_out/industry_avail_output.txt。
用法（在 MASTER/ 下）：python r3_industry_avail.py
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import r3_industry_common as C

out, say = C.open_out('industry_avail')
df = pd.read_csv('industry_raw.csv', dtype=str, encoding='utf-8-sig')
df.columns = [c.strip().lstrip('﻿') for c in df.columns]
assert list(df.columns) == ['股票代码', '计入日期', '行业代码', '更新日期'], df.columns
assert df.notna().all().all()
df['inc'] = pd.to_datetime(df['计入日期']); df['upd'] = pd.to_datetime(df['更新日期'])
df['lag'] = (df.upd - df.inc).dt.total_seconds() / 86400.0
say('industry_raw.csv 共 %d 条记录；计入日期 %s..%s；更新日期 %s..%s' % (
    len(df), df.inc.min().date(), df.inc.max().date(), df.upd.min(), df.upd.max()))
say('更新日期早于计入日期的记录 %d 条' % (df.lag < 0).sum())


def block(nm, m):
    s = df[m]
    lag = s.lag
    say('\n--- %s：%d 条记录 ---' % (nm, len(s)))
    say('  更新日期比计入日期晚一年以上（> 365 天）：%d 条，占 %.1f%%' % ((lag > 365).sum(), 100 * (lag > 365).mean()))
    say('  间隔天数：中位数 %.0f；p10 %.0f  p25 %.0f  p75 %.0f  p90 %.0f；最小 %.1f 最大 %.0f' % (
        lag.median(), lag.quantile(.1), lag.quantile(.25), lag.quantile(.75), lag.quantile(.9), lag.min(), lag.max()))
    say('  间隔 ≤1 天 %d 条（%.1f%%），≤7 天 %d 条（%.1f%%），≤30 天 %d 条（%.1f%%）' % (
        (lag <= 1).sum(), 100 * (lag <= 1).mean(), (lag <= 7).sum(), 100 * (lag <= 7).mean(), (lag <= 30).sum(), 100 * (lag <= 30).mean()))
    by = s.upd.dt.year.value_counts().sort_index()
    say('  按更新年份：' + '，'.join('%d 年 %d 条' % (k, v) for k, v in by.items()))


block('计入日期在 611 天测试窗口 %s..%s' % (C.START, C.END), (df.inc >= C.START) & (df.inc <= C.END))
block('（核查者口径）计入日期在 2020-07-01..2022-12-31 整月', (df.inc >= '2020-07-01') & (df.inc <= '2022-12-31'))

b = df[df.inc == pd.Timestamp(C.SWITCH)]
ud = b.upd.dt.normalize()
say('\n--- %s 批次（申万 2021 版生效日）：%d 条记录 ---' % (C.SWITCH, len(b)))
say('  当天（2021-07-30）更新 %d 条；次日（2021-07-31）更新 %d 条（%.1f%%）；2021-08-31 之前更新 %d 条；2022 年及以后更新 %d 条（%.1f%%）' % (
    (ud == '2021-07-30').sum(), (ud == '2021-07-31').sum(), 100 * (ud == '2021-07-31').mean(),
    (ud < '2021-09-01').sum(), (ud >= '2022-01-01').sum(), 100 * (ud >= '2022-01-01').mean()))
say('  更新日期最多的 8 天：' + '，'.join('%s %d 条' % (k.date(), v) for k, v in ud.value_counts().head(8).items()))
say('  该批次间隔天数中位数 %.0f' % b.lag.median())
nb = df[(df.inc >= '2021-07-29') & (df.inc < '2021-07-31') & (df.inc != pd.Timestamp(C.SWITCH))]
say('  （批次附近、计入日期不是 2021-07-30 00:00 的记录 %d 条，不计入该批次：%s）' % (
    len(nb), '；'.join('%s 计入 %s 更新 %s 代码 %s' % (r['股票代码'], r['计入日期'], r['更新日期'], r['行业代码']) for _, r in nb.iterrows())))
out.close()
