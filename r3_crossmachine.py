"""台账 #75 跨机器的臂间耦合（2026-10-12 新增；第五轮 SPEC5 3.7，计算机类期刊复核报告 E5）。只用 CPU，只读输入。

问题：同一种子在另一台机器上训练，结果与原机器不同（#48）；若一个比较的两臂分在两台机器上训练，配对还剩多少耦合？
数据：CSI300，611 天（2020-07-01..2022-12-30）。本机 RTX 5060 Ti 训练的原版 MASTER（preds tag local_base，seeds 0、1，见 #48）；
      服务器 RTX 5090 训练的 MASTER（base）、普通图模型（graph_gat）与对齐图模型（graph_gat_si），各 seeds 0–15。全部在本机推理。
(1) 同种子跨机器的相似度：本机 seed s 对服务器 seed s 的逐股预测秩相关（逐日截面 Spearman 的均值）与逐日 RankIC 序列的 Pearson 相关；
    参照：本机 seed s 对服务器其他 15 个种子；服务器不同种子之间（预测秩相关取 seeds 0–5 的 15 对，逐日 RankIC 相关取全部 120 对）。
(2) 臂间耦合：图模型 seed s 对 MASTER seed s 的逐日 RankIC 相关与逐日差的 SD，分「同机」（两臂都在服务器上训练）与
    「跨机」（MASTER 用本机训练的同种子），普通与对齐两种设计；参照：图模型 seed s 对服务器 MASTER 其他 15 个种子的均值。
逐日 RankIC：日内丢掉缺失标签后预测与标签的 Spearman，与 preds/*_daily.csv 的 RIC 核对（差 < 1e-9）。
输入：preds/csi300_{local_base,base,graph_gat,graph_gat_si}.npz、preds/csi300_{同上}_daily.csv。
输出：r3_out/crossmachine_output.txt（每次运行重写）、r3_out/crossmachine.csv（各配对的指标）。
用法（在 MASTER/ 下；脚本先切到自身所在目录）：PYTHONIOENCODING=utf-8 python r3_crossmachine.py
"""
import os
import numpy as np, pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
OUTD = os.path.join(ROOT, 'r3_out')
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'crossmachine_output.txt'), 'w', encoding='utf-8')


def say(s=''):
    print(s, flush=True)
    out.write(s + '\n'); out.flush()


START, END, U = '2020-07-01', '2022-12-30', 'csi300'
TAGS = ('local_base', 'base', 'graph_gat', 'graph_gat_si')
Z = {t: np.load(os.path.join('preds', '%s_%s.npz' % (U, t))) for t in TAGS}
z0 = Z['base']
cut, dates, labels = z0['cut'], z0['dates'], z0['labels']
for t in TAGS:
    assert np.array_equal(Z[t]['cut'], cut) and np.array_equal(Z[t]['dates'], dates) and np.array_equal(Z[t]['inst'], z0['inst'])
    assert np.array_equal(Z[t]['labels'], labels, equal_nan=True)
assert list(Z['local_base']['seeds']) == [0, 1]
for t in ('base', 'graph_gat', 'graph_gat_si'):
    assert list(Z[t]['seeds']) == list(range(16)), t
d0 = int(np.searchsorted(dates, START))
assert dates[d0] == START and dates[-1] == END and len(dates) - d0 == 611
DAYS = [(int(cut[i]), int(cut[i + 1])) for i in range(d0, len(dates))]
VALID = [~np.isnan(labels[a:b]) for a, b in DAYS]


def dric(p):
    return np.array([stats.spearmanr(p[a:b][v], labels[a:b][v])[0] for (a, b), v in zip(DAYS, VALID)])


def pred_r(p, q):
    return float(np.mean([stats.spearmanr(p[a:b], q[a:b])[0] for a, b in DAYS]))


def pred(t, s):
    return Z[t]['preds'][list(Z[t]['seeds']).index(s)]


RIC = {}
for t in TAGS:
    q = pd.read_csv(os.path.join('preds', '%s_%s_daily.csv' % (U, t)))
    q = q[q.date >= START]
    for s in Z[t]['seeds']:
        s = int(s)
        RIC[t, s] = dric(pred(t, s))
        ref = q[q.seed == s].sort_values('date')
        assert list(ref.date) == [str(x) for x in dates[d0:]], (t, s)
        assert np.abs(ref.RIC.to_numpy() - RIC[t, s]).max() < 1e-9, (t, s, np.abs(ref.RIC.to_numpy() - RIC[t, s]).max())
say('核对：本脚本的逐日 RankIC 与 preds/csi300_{%s}_daily.csv 的 611 天 RIC 逐日一致（差 < 1e-9）' % ','.join(TAGS))
ROWS = []

say('\n' + '=' * 100)
say('(1) 同种子跨机器（本机 5060 Ti 训练的 MASTER 对服务器 5090 训练的 MASTER），CSI300，611 天')
say('=' * 100)
for s in (0, 1):
    say('  seed %d：611 天 RankIC 本机 %.6f，服务器 %.6f，差 %+.5f' % (s, RIC['local_base', s].mean(), RIC['base', s].mean(),
                                                               RIC['local_base', s].mean() - RIC['base', s].mean()))
for s in (0, 1):
    pl = pred('local_base', s)
    sp, sd_ = pred_r(pl, pred('base', s)), np.corrcoef(RIC['local_base', s], RIC['base', s])[0, 1]
    op = [pred_r(pl, pred('base', t)) for t in range(16) if t != s]
    od = [np.corrcoef(RIC['local_base', s], RIC['base', t])[0, 1] for t in range(16) if t != s]
    say('  本机 seed %d 对服务器同种子：逐股预测秩相关 %.4f，逐日 RankIC 相关 %.4f' % (s, sp, sd_))
    say('  本机 seed %d 对服务器其他 15 个种子：预测秩相关均值 %.4f [%.4f, %.4f]，逐日 RankIC 相关均值 %.4f [%.4f, %.4f]' % (
        s, np.mean(op), min(op), max(op), np.mean(od), min(od), max(od)))
    ROWS += [dict(block='same_seed_cross_machine', a='local_base', b='base', seed_a=s, seed_b=s, pred_r=sp, dric_r=sd_),
             dict(block='local_vs_other_server_seeds_mean', a='local_base', b='base', seed_a=s, seed_b=-1,
                  pred_r=np.mean(op), dric_r=np.mean(od))]
pp = [pred_r(pred('base', a), pred('base', b)) for a in range(6) for b in range(a + 1, 6)]
dd = [np.corrcoef(RIC['base', a], RIC['base', b])[0, 1] for a in range(16) for b in range(a + 1, 16)]
say('  服务器不同种子之间：预测秩相关均值 %.4f（seeds 0–5 的 %d 对），逐日 RankIC 相关均值 %.4f（%d 对）' % (
    np.mean(pp), len(pp), np.mean(dd), len(dd)))
ROWS.append(dict(block='server_diff_seeds_mean', a='base', b='base', seed_a=-1, seed_b=-1, pred_r=np.mean(pp), dric_r=np.mean(dd)))

say('\n' + '=' * 100)
say('(2) 臂间耦合：图模型 seed s 对 MASTER seed s 的逐日 RankIC 相关 r 与逐日差的 SD（CSI300，611 天）')
say('    同机 = 两臂都在服务器训练；跨机 = MASTER 换成本机训练的同种子；其他种子 = 对服务器 MASTER 其他 15 个种子的均值')
say('=' * 100)
NM = {'graph_gat': '普通 plain  ', 'graph_gat_si': '对齐 aligned'}
for g in ('graph_gat', 'graph_gat_si'):
    for s in (0, 1):
        G = RIC[g, s]
        same = (np.corrcoef(RIC['base', s], G)[0, 1], np.std(G - RIC['base', s], ddof=1))
        cross = (np.corrcoef(RIC['local_base', s], G)[0, 1], np.std(G - RIC['local_base', s], ddof=1))
        oth = [(np.corrcoef(RIC['base', t], G)[0, 1], np.std(G - RIC['base', t], ddof=1)) for t in range(16) if t != s]
        gp_same = pred_r(pred(g, s), pred('base', s))
        say('  %s seed %d | 同机 r %.4f  差 SD %.5f | 跨机 r %.4f  差 SD %.5f | 其他种子 r %.4f  差 SD %.5f | 同机逐股预测秩相关 %.4f' % (
            NM[g], s, same[0], same[1], cross[0], cross[1], np.mean([x[0] for x in oth]), np.mean([x[1] for x in oth]), gp_same))
        ROWS += [dict(block='arm_same_machine', a=g, b='base', seed_a=s, seed_b=s, pred_r=gp_same, dric_r=same[0], sd_diff=same[1]),
                 dict(block='arm_cross_machine', a=g, b='local_base', seed_a=s, seed_b=s, dric_r=cross[0], sd_diff=cross[1]),
                 dict(block='arm_other_seeds_mean', a=g, b='base', seed_a=s, seed_b=-1,
                      dric_r=np.mean([x[0] for x in oth]), sd_diff=np.mean([x[1] for x in oth]))]

pd.DataFrame(ROWS).to_csv(os.path.join(OUTD, 'crossmachine.csv'), index=False)
say('\n输出：r3_out/crossmachine_output.txt、r3_out/crossmachine.csv')
out.close()
