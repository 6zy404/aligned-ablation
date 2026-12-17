"""停止准则探针（台账 #47(c) / #12、config.md 第十一节）的 611 天复算（2026-10-10，611 天切换；只读 CPU 脚本）。
目的：probe_stopping.py（seed 0，40 轮，每轮在验证集与测试集上各 predict 一次）已在 w611/ 下以
  MASTER_TEST_START=declared 经 r3_dualwin.py 重跑：验证集只算声明段 2020-04-01..06-30（59 天），测试集只算 611 天，
  同时 r3_dualwin 记下了同一次运行在全部打分日（验证 67 天、测试 619 天）上的指标。
  本脚本按论文数字的原算法复算：
    r       = 40 轮逐轮「验证 RankIC」与「测试 RankIC」的 Pearson 相关（np.corrcoef）；另报准则触发前 26 轮（0..25）的 r；
    准则轮  = 训练损失首次 <= 0.95 的轮次（作者准则，原运行为 epoch 25）；
    早停代价 = 测试 RankIC[验证 RankIC 最高的轮次] − 测试 RankIC[准则轮]（原运行：epoch 4，−0.01568）；
    另报测试峰值（作弊天花板）、十轮分段均值、逐轮测试 RankIC 的 SD，以及 ep12.py 的 epoch 12 − epoch 25 差。
  三组并排：(A) 原运行 MASTER/probe_stopping.json（67 / 619 天）；(B) 本次重跑的全部打分日（67 / 619 天，来自 dualwin 记录）；
  (C) 本次重跑的声明窗口（59 / 611 天，即 w611/probe_stopping.json）。并核对 (A) 与本次重跑的逐轮训练损失、(A) 与 (B) 的逐轮指标。
输入：probe_stopping.json（原运行）、w611/probe_stopping.json、w611/dualwin_probe_stopping.csv。
窗口：(C) 为正式口径（验证 59 天 / 测试 611 天）；(A)(B) 为旧口径，仅作对照。
输出：r3_out/probe_output.txt（每次运行重写）。
用法：在 MASTER/ 下 python r3_probe.py
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(ROOT, 'r3_out')
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'probe_output.txt'), 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.write(s + '\n')
    out.flush()


A = json.load(open(os.path.join(ROOT, 'probe_stopping.json'), encoding='utf-8'))
C = json.load(open(os.path.join(ROOT, 'w611', 'probe_stopping.json'), encoding='utf-8'))
L = pd.read_csv(os.path.join(ROOT, 'w611', 'dualwin_probe_stopping.csv'))
assert len(A) == 40 and len(C) == 40 and len(L) == 80
V, T = L[L.n_all == 67].reset_index(drop=True), L[L.n_all == 619].reset_index(drop=True)
assert len(V) == 40 and len(T) == 40
assert (V.n_win == 59).all() and (V.first_win == '2020-04-01').all() and (T.n_win == 611).all() and (T.first_win == '2020-07-01').all()
# dualwin 记录的窗口值必须与 w611/probe_stopping.json 完全相同（同一次运行、同一套数）
assert np.abs(V.RIC_win.values - np.array([r['valid_ric'] for r in C])).max() < 1e-12
assert np.abs(T.RIC_win.values - np.array([r['test_ric'] for r in C])).max() < 1e-12
B = [dict(epoch=r['epoch'], train_loss=r['train_loss'], valid_ic=V.IC_all[i], valid_ric=V.RIC_all[i],
          test_ic=T.IC_all[i], test_ric=T.RIC_all[i]) for i, r in enumerate(C)]

la = np.array([r['train_loss'] for r in A])
lc = np.array([r['train_loss'] for r in C])
say('核对：原运行与本次重跑的逐轮训练损失最大差 %.1e（40 轮；0 表示训练轨迹逐位相同）' % np.abs(la - lc).max())
for key in ('valid_ric', 'test_ric', 'valid_ic', 'test_ic'):
    say('核对：原运行 %-9s 与本次重跑全部打分日（67/619 天）逐轮最大差 %.1e' % (key, np.abs(np.array([r[key] for r in A]) - np.array([r[key] for r in B])).max()))


def analyse(R, nm):
    v = np.array([r['valid_ric'] for r in R])
    t = np.array([r['test_ric'] for r in R])
    loss = np.array([r['train_loss'] for r in R])
    fired = int(np.argmax(loss <= 0.95)) if (loss <= 0.95).any() else None
    say('\n--- %s ---' % nm)
    say('逐轮 验证 RankIC 与 测试 RankIC 的 Pearson 相关（40 轮）r = %.3f（%.5f）；准则触发前 %d 轮（0..%d）r = %.3f' % (
        np.corrcoef(v, t)[0, 1], np.corrcoef(v, t)[0, 1], fired + 1, fired, np.corrcoef(v[:fired + 1], t[:fired + 1])[0, 1]))
    vp, tp = int(v.argmax()), int(t.argmax())
    say('作者准则（训练损失首次 <= 0.95）触发于 epoch %d：测试 RankIC %.5f' % (fired, t[fired]))
    say('验证集峰值 epoch %d（验证 RankIC %.5f）：测试 RankIC %.5f；按验证集早停的代价 = %+.5f' % (vp, v[vp], t[vp], t[vp] - t[fired]))
    say('测试集峰值 epoch %d（作弊天花板）：测试 RankIC %.5f，相对准则 %+.5f' % (tp, t[tp], t[tp] - t[fired]))
    say('测试 RankIC 十轮分段均值：%s；逐轮测试 RankIC SD %.5f' % (
        ' → '.join('ep%d–%d %.4f' % (a, a + 9, t[a:a + 10].mean()) for a in (0, 10, 20, 30)), t.std(ddof=1)))
    say('ep12.py：epoch 12 − epoch 25 测试 RankIC %+.5f（epoch 12 %.5f，epoch 25 %.5f）' % (t[12] - t[25], t[12], t[25]))
    return dict(r=np.corrcoef(v, t)[0, 1], cost=t[vp] - t[fired], vpeak=vp, fired=fired)


ra = analyse(A, '(A) 原运行 MASTER/probe_stopping.json：验证 67 天 / 测试 619 天（旧口径）')
rb = analyse(B, '(B) 本次重跑，全部打分日：验证 67 天 / 测试 619 天（旧口径，来自 dualwin 记录）')
rc = analyse(C, '(C) 本次重跑，声明窗口：验证 59 天（2020-04-01..06-30）/ 测试 611 天（2020-07-01..2022-12-30），正式口径')
say('\n汇总：r  原运行 %.3f | 重跑 619 %.3f | 重跑 611 %.3f；早停代价（验证峰值 epoch %d / %d / %d）%+.5f | %+.5f | %+.5f' % (
    ra['r'], rb['r'], rc['r'], ra['vpeak'], rb['vpeak'], rc['vpeak'], ra['cost'], rb['cost'], rc['cost']))
out.close()
