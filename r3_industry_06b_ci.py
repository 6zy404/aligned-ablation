"""行业内 Spearman 差的种子层面 95% 置信区间（2026-10-11，第三份审阅 06b；台账 #58）。
目的：r3_industry_06b.py 只打印各组 − MASTER 的均值、正数个数与 p，没有打印区间；论文对去均值组写
「行业内排序没有可检出的变化」时需要给出区间。本脚本只读 r3_industry_06b.py 写出的逐种子结果，
按种子配对（种子 0–15）求差，给出均值、SD、t 分布 95% 区间与 t p。
输入：r3_out/industry_06b_seeds.csv（列 universe, tag, seed, RankIC, within；611 天）。
窗口：611 天（与输入相同）。
输出：r3_out/industry_06b_ci_output.txt。
用法：python r3_industry_06b_ci.py"""
import numpy as np, pandas as pd
from scipy import stats

d = pd.read_csv('r3_out/industry_06b_seeds.csv')
out = open('r3_out/industry_06b_ci_output.txt', 'w', encoding='utf-8')


def say(s):
    print(s); out.write(s + '\n')


say('行业内 Spearman（within）与 RankIC：各组 − MASTER，按种子配对，n=16，t 分布 95% 区间（611 天）')
for U in ('csi300', 'csi800'):
    b = d[(d.universe == U) & (d.tag == 'base')].set_index('seed').sort_index()
    assert list(b.index) == list(range(16))
    for tag in ('base_dm', 'graph_gat_si', 'graph_gat_rand_si', 'base_ind_si', 'graph_gat_fixed_si'):
        a = d[(d.universe == U) & (d.tag == tag)].set_index('seed').sort_index()
        assert list(a.index) == list(range(16))
        for col in ('within', 'RankIC'):
            x = (a[col] - b[col]).values
            m, s = x.mean(), x.std(ddof=1)
            h = stats.t.ppf(0.975, 15) * s / np.sqrt(16)
            say('%s %-19s %-6s %+.5f  SD %.5f  >0 %2d/16  t p=%.2g  95%%CI [%+.5f, %+.5f]' % (
                U, tag, col, m, s, (x > 0).sum(), stats.ttest_1samp(x, 0).pvalue, m - h, m + h))
out.close()
