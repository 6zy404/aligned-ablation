"""实验设置用的数据与协议事实（数字台账 #27 #31）：
  各股票池、各切分的交易日数、起止日期、每日股票数、不同股票数、回看长度、列数、标签缺失比例；
  224 个结果文件的学习率、轮数、停止轮次。输出 data_stats_output.txt。
2026-10-10：qlib 0.9.7 的 get_index 不看 start_idx，验证/测试 pickle 会连同回看补齐日（03-20..03-31、06-17..06-30）一起统计。
  设环境变量 MASTER_TEST_START 时只统计该日期及以后的日子：取值为日期（如 2020-07-01），或 declared（各 pickle 自己声明的
  起点 dl.start：训练 2008-01-01、验证 2020-04-01、测试 2020-07-01），与 base_model.SequenceModel.predict 同一语义
  （给定日期而该切分没有一天落在其后时不筛）。筛选时输出写 data_stats_output_<取值>.txt，不覆盖原输出；默认不设，行为与原版相同。"""
import glob, os, pickle, gc, numpy as np, pandas as pd
_START = os.environ.get('MASTER_TEST_START')   # 2026-10-10：声明区段筛选，见文件头
out = open('data_stats_output.txt' if not _START else 'data_stats_output_%s.txt' % _START, 'w', encoding='utf-8')
def say(s):
    print(s, flush=True); out.write(s + '\n')
if _START: say('MASTER_TEST_START=%s：只统计各切分声明起点（或给定日期）及以后的日子' % _START)
for U in ('csi300', 'csi800'):
    for sp in ('train', 'valid', 'test'):
        dl = pickle.load(open('data/opensource/%s_dl_%s.pkl' % (U, sp), 'rb'))
        idx = dl.get_index(); arr = dl.data_arr; lab = arr[:, -1]
        # 2026-10-10：声明区段筛选。data_arr 比索引多 qlib 末尾补的一行全 NaN，其余各行与 get_index 同序（已对测试集标签逐行核对）；
        # 筛选时标签缺失比例只在保留日子的样本行上算。不设 MASTER_TEST_START 时这段不执行。
        st = (str(getattr(dl, 'start', '') or '')[:10] or None) if _START == 'declared' else _START
        if st:
            keep = np.asarray(idx.get_level_values('datetime') >= pd.Timestamp(st))
            if keep.any():
                assert len(arr) == len(idx) + 1 and np.isnan(arr[-1]).all(), (len(arr), len(idx))
                idx, lab = idx[keep], arr[:-1][keep, -1]
            else:
                st = None   # 与 predict 相同：没有一天落在其后时不筛
        cnt = pd.Series(1, index=idx).groupby(level='datetime').size()
        if sp == 'test' and st == '2020-07-01':   # 2026-10-10：声明测试段必须是 611 天、首日 2020-07-01
            assert len(cnt) == 611 and str(cnt.index.min().date()) == '2020-07-01', (len(cnt), cnt.index.min())
        say('%s %-5s 交易日 %4d  %s → %s  每日股票 均值 %.1f 最少 %d 最多 %d  不同股票 %d  回看 %s  列数 %d  标签缺失 %.2f%%' % (
            U, sp, len(cnt), cnt.index.min().date(), cnt.index.max().date(), cnt.mean(), cnt.min(), cnt.max(),
            idx.get_level_values('instrument').nunique(), dl.step_len, arr.shape[1], 100 * np.isnan(lab).mean()))
        if st: say('      声明起点 dl.start=%s，统计起点 %s，样本 %d 行，标签缺失 %d 行（%.4f%%）' % (
            str(dl.start)[:10], st, len(lab), int(np.isnan(lab).sum()), 100 * np.isnan(lab).mean()))
        del dl, arr, lab; gc.collect()
for U in ('csi300', 'csi800'):
    fs = glob.glob('backup_server/results_%s/*.csv' % U)
    d = pd.concat([pd.read_csv(f).assign(f=os.path.basename(f)) for f in fs])
    bl = d[~d.f.str.startswith('base_')]
    say('%s 结果文件 %d 个：基线 lr %s；全部 n_epoch %s、stopped_at_epoch %s；种子 %s' % (U, len(d), sorted(bl.lr.unique()),
        sorted(d.n_epoch.unique()), sorted(d.stopped_at_epoch.unique()), sorted(d.seed.unique())))
out.close()
