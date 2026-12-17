"""双窗口运行器（2026-10-10，第三份审阅意见 05：测试窗口改为发布方声明的 611 天）。
目的：原样运行一个已有脚本（graph_swap_test.py、leak_test.py、probe_stopping.py），不改它的任何逻辑，
同时在每次 SequenceModel.predict 调用时记下逐日 IC / RankIC，把这一次调用在
  (a) 全部打分日（测试集 619 天、验证集 67 天，即旧口径）与
  (b) MASTER_TEST_START 指定的窗口（测试集 611 天、验证集 59 天）
上的指标都写下来，使同一次运行同时给出 619 与 611 两套数字；并核对 predict 返回的指标与按窗口重算的值一致。
做法：只在 predict 调用期间临时把 base_model.calc_ic 换成「照常计算并返回、顺手记一笔」的包装；
不新增任何数据迭代、不消耗任何随机数，所以模型、预测与训练轨迹与直接运行该脚本逐位相同。
输入：被运行脚本及其参数；环境变量 MASTER_TEST_START（日期如 2020-07-01，或 declared），必须设置。
窗口：(a) 全部打分日；(b) MASTER_TEST_START 窗口（与 base_model.predict 的筛法相同）。
输出：被运行脚本自己的输出不变；另在当前目录写 dualwin_<脚本名>[_<参数>].csv（每次 predict 调用一行），
并在标准输出打印以 [dualwin] 开头的行。
用法：cd w611 && MASTER_TEST_START=2020-07-01 python ../r3_dualwin.py ../graph_swap_test.py --universe csi300
"""
import csv
import os
import runpy
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import base_model  # noqa: E402

START = os.environ.get('MASTER_TEST_START')
assert START, '必须设置环境变量 MASTER_TEST_START（日期或 declared）'
assert len(sys.argv) >= 2, '用法: python r3_dualwin.py <脚本> [参数...]'
SCRIPT = os.path.abspath(sys.argv[1])
ARGS = sys.argv[2:]
TAG = os.path.splitext(os.path.basename(SCRIPT))[0] + ''.join('_' + a.lstrip('-') for a in ARGS)
LOG = os.path.abspath('dualwin_%s.csv' % TAG)
COLS = ['call', 'n_all', 'first_all', 'IC_all', 'ICIR_all', 'RIC_all', 'RICIR_all',
        'win_start', 'n_win', 'first_win', 'IC_win', 'ICIR_win', 'RIC_win', 'RICIR_win', 'RIC_returned']
_fh = open(LOG, 'w', newline='', encoding='utf-8')
_w = csv.writer(_fh)
_w.writerow(COLS)
_fh.flush()

_orig_predict = base_model.SequenceModel.predict
_orig_calc = base_model.calc_ic
_n = [0]


def _metrics(ic, ric):
    ic, ric = list(ic), list(ric)
    return np.mean(ic), np.mean(ic) / np.std(ic), np.mean(ric), np.mean(ric) / np.std(ric)


def _predict(self, dl_test):
    rec = []

    def _calc(pred, label):
        r = _orig_calc(pred, label)
        rec.append(r)
        return r

    base_model.calc_ic = _calc
    try:
        predictions, met = _orig_predict(self, dl_test)
    finally:
        base_model.calc_ic = _orig_calc
    dates = [str(d)[:10] for d in pd.unique(dl_test.get_index().get_level_values('datetime'))]
    assert len(dates) == len(rec), (len(dates), len(rec))
    # 与 base_model.predict 的筛法相同：declared 取数据集自己的 dl.start；给定日期而无一天落在其后时不筛
    st = str(getattr(dl_test, 'start', '') or '')[:10] if START == 'declared' else START
    keep = [d >= st for d in dates] if st else [True] * len(dates)
    if not any(keep):
        keep = [True] * len(dates)
    ic = [r[0] for r in rec]
    ric = [r[1] for r in rec]
    a = _metrics(ic, ric)
    b = _metrics([v for v, k in zip(ic, keep) if k], [v for v, k in zip(ric, keep) if k])
    # predict 返回值必须等于本包装按同一窗口重算的值（同样的数、同样的顺序）
    assert abs(float(met['RIC']) - b[2]) < 1e-12 and abs(float(met['IC']) - b[0]) < 1e-12, (met, b)
    _n[0] += 1
    first_win = dates[keep.index(True)]
    row = [_n[0], len(dates), dates[0], *a, st, int(sum(keep)), first_win, *b, float(met['RIC'])]
    _w.writerow(row)
    _fh.flush()
    print('[dualwin] call %d: 全部 %d 天(自 %s) IC %.5f RankIC %.5f | 窗口 %d 天(自 %s) IC %.5f RankIC %.5f'
          % (_n[0], len(dates), dates[0], a[0], a[2], sum(keep), first_win, b[0], b[2]), flush=True)
    return predictions, met


base_model.SequenceModel.predict = _predict
sys.argv = [SCRIPT] + ARGS
try:
    runpy.run_path(SCRIPT, run_name='__main__')
finally:
    _fh.close()
    print('[dualwin] 共 %d 次 predict 调用，记录写入 %s' % (_n[0], LOG), flush=True)
