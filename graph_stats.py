"""行业图统计（论文实验设置用，数字台账 #28）：
  测试期每个交易日的行业数、密度、平均同行数、缺行业股票数（CSI300 / CSI800，全部 619 天）；
  训练+测试全部交易日扫描是否有新旧申万代码在同一天混用。输出 graph_stats_output.txt。
密度 = Σ g(g−1) / (n(n−1))，平均同行数 = Σ g(g−1) / n（g 为当天各行业组的股票数；缺行业的股票为孤立点），与 IndustryGraph.build_adj 一致。
2026-10-10：qlib 0.9.7 的 get_index 不看 start_idx，测试 pickle 会连同 06-17..06-30 这 8 个回看补齐日一起统计。
  设环境变量 MASTER_TEST_START 时只统计该日期及以后的日子：取值为日期（如 2020-07-01），或 declared（各 pickle 自己声明的
  起点 dl.start：训练 2008-01-01、测试 2020-07-01），与 base_model.SequenceModel.predict 同一语义（给定日期而该切分没有
  一天落在其后时不筛）。筛选时输出写 graph_stats_output_<取值>.txt，不覆盖原输出；默认不设，行为与原版相同。"""
import os, pickle, pandas as pd
from industry_graph import IndustryGraph, normalize_code
_START = os.environ.get('MASTER_TEST_START')   # 2026-10-10：声明区段筛选，见文件头
ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)
tab = ig.table.dropna(subset=['start_date']).sort_values('start_date')
OLD = {'25', '26', '31', '32', '44', '47'}                                   # 2014 年前独有的一级代码
NEW14 = {'28', '48', '49', '61', '62', '63', '64', '65', '71', '72', '73'}  # 2014 版新增
NEW21 = {'74', '75', '76', '77'}                                             # 2021 版新增（21 采掘拆分等）
out = open('graph_stats_output.txt' if not _START else 'graph_stats_output_%s.txt' % _START, 'w', encoding='utf-8')
def say(s):
    print(s, flush=True); out.write(s + '\n')
if _START: say('MASTER_TEST_START=%s：只统计各切分声明起点（或给定日期）及以后的日子' % _START)
say('申万历史中计入日期最集中的日子（记录数）：' + '，'.join('%s %d' % (d.date(), n) for d, n in tab.start_date.value_counts().head(4).items()))
for U in ('csi300', 'csi800'):
    for sp in ('train', 'test'):
        dl = pickle.load(open('data/opensource/%s_dl_%s.pkl' % (U, sp), 'rb')); idx = dl.get_index()
        # 2026-10-10：声明区段筛选（见文件头）；不设 MASTER_TEST_START 时这段不执行
        st = (str(getattr(dl, 'start', '') or '')[:10] or None) if _START == 'declared' else _START
        if st:
            keep = idx.get_level_values('datetime') >= pd.Timestamp(st)
            if keep.any():
                idx = idx[keep]
                say('  %s %s：声明起点 dl.start=%s，统计起点 %s' % (U, sp, str(dl.start)[:10], st))
                if sp == 'test' and st == '2020-07-01':   # 声明测试段必须是 611 天、首日 2020-07-01
                    dd = idx.get_level_values('datetime').unique()
                    assert len(dd) == 611 and str(dd.min().date()) == '2020-07-01', (len(dd), dd.min())
        del dl
        df = pd.DataFrame({'d': idx.get_level_values('datetime'), 'sym': [normalize_code(i) for i in idx.get_level_values('instrument')]})
        rows, mixed = [], []
        for d, g in df.groupby('d'):
            lab = tab[tab.start_date <= d].groupby('symbol').industry.last().reindex(g.sym.values)
            n = len(lab); sizes = lab.dropna().value_counts(); e = float((sizes * (sizes - 1)).sum())
            codes = set(sizes.index)
            if (codes & OLD and codes & NEW14) or ('21' in codes and codes & NEW21) or (codes & OLD and codes & NEW21):
                mixed.append(str(d.date()))
            rows.append(dict(n=n, miss=int(lab.isna().sum()), n_ind=len(sizes), density=e / (n * (n - 1)), peers=e / n))
        r = pd.DataFrame(rows)
        say('%s %-5s %4d 个交易日 | 版本混用 %d 天 | 缺行业股票 每天最多 %d | 行业数 %d–%d | 密度 %.4f–%.4f（均值 %.4f）| 平均同行数 %.2f–%.2f（均值 %.2f）' % (
            U, sp, len(r), len(mixed), r.miss.max(), r.n_ind.min(), r.n_ind.max(), r.density.min(), r.density.max(), r.density.mean(),
            r.peers.min(), r.peers.max(), r.peers.mean()))
        if mixed: say('   混用日期示例：%s' % mixed[:5])
out.close()
