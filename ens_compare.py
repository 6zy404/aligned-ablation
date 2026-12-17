"""集成对比：16 个真实图 GAT、16 个随机图 GAT、16 个基线 MASTER 各自集成后比较（统一协议权重）。
问题：行业图相对随机图 / 基线的增益，在集成把种子噪声平均掉之后还在不在。
用法：python ens_compare.py                    # CSI300（数字台账 #32），输出文件名不带后缀
      python ens_compare.py --universe csi800  # CSI800（B800 结果下载后），输出文件名带 _csi800
步骤：
  1. 逐个加载 48 个权重预测测试集；每个单模型 RankIC 必须与结果文件记录一致（容差 2e-4），否则停止。
  2. 快速 RankIC 函数先对 k=1 与 predict() 的结果逐个核对（容差 1e-9），再用于集成。
  3. 同一组种子（配对）下三组各自集成：k=1（16 个）、k=2（穷举 120）、k=4/8（各 300 组随机）、k=16（全部）。
  4. 互不重叠的种子分组作独立重复：k=8 两半、k=4 四组，各 2000 次随机划分，统计「每个重复里都更好」的比例。
  5. k=16 集成之间的逐日 DM-HAC（lag 5）——只回答「这两个集成模型是否不同」，不是方法层面的检验。
预测存 ens_compare{后缀}_preds.npz，重新分析不需要 GPU。
2026-10-10（第三份审阅，主口径改为 611 天）：若当前目录的 ens_compare{后缀}_preds.npz 带 dates 键（build_w611.py 生成的
w611/ 镜像，2020-07-01..2022-12-30 共 611 天），则直接读其中的预测，不推理、不读测试集 pkl、不重存 npz；
步骤 1–2 改为：断言 611 天且首日 2020-07-01，每个单模型的逐日 RankIC 均值与 w611 结果文件逐个核对（容差 2e-6）。
其余步骤与随机数种子不变（子集抽取与 619 天版本相同）。在 MASTER/ 下对原文件运行时行为与以前完全相同。
用法：cd w611 && python ../ens_compare.py [--universe csi800]"""
import argparse, pickle, itertools, sys, numpy as np, pandas as pd, torch
from scipy import stats
from master import MASTERModel
from industry_graph import IndustryGraph

ap = argparse.ArgumentParser(); ap.add_argument('--universe', default='csi300', choices=['csi300', 'csi800'])
U = ap.parse_args().universe
SUF = '' if U == 'csi300' else '_' + U                        # CSI300 保持原文件名，台账 #32 的重现命令不变
BETA = {'csi300': 5, 'csi800': 2}[U]                          # 与 main.py 相同
RB = {'csi300': 'results_B', 'csi800': 'results_B800'}[U]
SEEDS = list(range(16))
M, R = 'backup_server/model', 'backup_server'
GROUPS = {  # 组名: (模型开关, 随机图种子, 权重, 记录)
    'base': (dict(use_graph=False), None, M + '/%s_opensource_base_%%d.pkl' % U, R + '/results_%s/base_%%d.csv' % U),
    'real': (dict(use_graph=True, graph_mode='gat', gate_init=0.1), None, M + '/%s_opensource_graph_gat_%%d.pkl' % U, R + '/%s/graph_gat_%%d.csv' % RB),
    'rand': (dict(use_graph=True, graph_mode='gat', gate_init=0.1), 42, M + '/%s_opensource_graph_gat_rand_%%d.pkl' % U, R + '/%s/graph_gat_rand_%%d.csv' % RB),
}
out = open('ens_compare%s_output.txt' % SUF, 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
say('股票池 %s，beta=%d' % (U, BETA))

NPZ = 'ens_compare%s_preds.npz' % SUF
try:   # 2026-10-10：带 dates 键的预测文件只存在于 w611/ 镜像 → 611 天模式
    with np.load(NPZ) as _z: W611 = 'dates' in _z.files
except FileNotFoundError:
    W611 = False
dl = None if W611 else pickle.load(open('data/opensource/%s_dl_test.pkl' % U, 'rb'))
P, rec, pred_ric, labels, days = {}, {}, {}, None, None
if W611:   # 2026-10-10：读 w611 镜像里截好的 611 天预测（cut 已从 0 起算），断言窗口
    Z = np.load(NPZ); labels, cut, dates = Z['labels'], Z['cut'], Z['dates']
    assert len(dates) == 611 and dates[0] == '2020-07-01' and dates[-1] == '2022-12-30', (len(dates), dates[0], dates[-1])
    assert len(cut) == 612 and cut[0] == 0 and cut[-1] == len(labels), (len(cut), cut[0], cut[-1], len(labels))
    days = [(a, b) for a, b in zip(cut[:-1], cut[1:])]
    say('611 天模式：读 %s（%d 天，%s..%s），不推理、不重存' % (NPZ, len(dates), dates[0], dates[-1]))
for g, (kw, shuf, wpath, cpath) in GROUPS.items():
    if W611:   # 2026-10-10：单模型与 w611 结果文件的核对放到下面快速 RankIC 函数定义之后
        P[g] = Z[g].astype(np.float64); rec[g] = [float(pd.read_csv(cpath % s).RankIC.iloc[0]) for s in SEEDS]
        assert P[g].shape == (len(SEEDS), len(labels)), (g, P[g].shape)
        continue
    ig = IndustryGraph('industry_raw.csv', level=1, shuffle_seed=shuf) if kw['use_graph'] else None
    P[g], rec[g], pred_ric[g] = [], [], []
    for s in SEEDS:
        m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=BETA,
                        gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                        train_stop_loss_thred=0.95, save_path='model', save_prefix='x', industry_graph=ig,
                        graph_kwargs=(dict(row_normalize=False, self_loop=False) if ig else None), **kw)
        m.load_param(wpath % s)
        preds, met = m.predict(dl)
        r = float(pd.read_csv(cpath % s).RankIC.iloc[0])
        if abs(met['RIC'] - r) > 2e-4:
            say('**%s seed %d 单模型 RankIC %.6f 与记录 %.6f 不符，停止**' % (g, s, met['RIC'], r)); sys.exit(1)
        P[g].append(preds.values.astype(np.float64)); rec[g].append(r); pred_ric[g].append(met['RIC'])
        if labels is None:
            idx = preds.index
            labels = np.concatenate([torch.squeeze(d, 0)[:, -1, -1].numpy() for d in m._init_data_loader(dl, shuffle=False, drop_last=False)])
            dt = np.asarray(idx.get_level_values('datetime')); cut = np.flatnonzero(np.r_[True, dt[1:] != dt[:-1], True])
            days = [(a, b) for a, b in zip(cut[:-1], cut[1:])]
        del m; torch.cuda.empty_cache()
    P[g] = np.vstack(P[g])
    say('%-4s 16 个单模型重算与记录最大差 %.1e（通过）' % (g, max(abs(a - b) for a, b in zip(pred_ric[g], rec[g]))))
if not W611:   # 2026-10-10：611 天模式不重存 npz
    np.savez_compressed('ens_compare%s_preds.npz' % SUF, labels=labels, cut=np.array([a for a, _ in days] + [days[-1][1]]), **P)

# 逐日 RankIC（与 pandas spearman 口径一致：先去掉 NaN 标签，再平均秩）
LR = []
for a, b in days:
    y = labels[a:b]; v = ~np.isnan(y); LR.append((v, stats.rankdata(y[v])))
def daily_ric(p):
    out_ = np.empty(len(days))
    for i, ((a, b), (v, ly)) in enumerate(zip(days, LR)):
        out_[i] = np.corrcoef(stats.rankdata(p[a:b][v]), ly)[0, 1]
    return out_
ric = lambda p: daily_ric(p).mean()
if W611:   # 2026-10-10：没有 predict()，快速 RankIC 直接与 w611 结果文件（611 天逐日 RankIC 均值）逐个核对
    for g in GROUPS:
        d_ = [abs(ric(P[g][s]) - rec[g][s]) for s in SEEDS]
        if max(d_) > 2e-6:
            say('**%s seed %d 611 天 RankIC 与 w611 记录相差 %.1e，停止**' % (g, int(np.argmax(d_)), max(d_))); sys.exit(1)
        say('%-4s 16 个单模型（611 天）与 w611 记录最大差 %.1e（通过，容差 2e-6）' % (g, max(d_)))
else:
    mx = max(abs(ric(P[g][s]) - pred_ric[g][s]) for g in GROUPS for s in SEEDS)
    say('快速 RankIC 函数与 predict() 最大差 %.1e' % mx); assert mx < 1e-9

say('\n=== 配对集成（三组用同一组种子）===')
say('%-3s %-5s %-19s %-19s %-19s | %-24s %-24s %-24s' % ('k', '组数', 'base', 'real', 'rand', 'real−rand（>0 比例）', 'real−base（>0 比例）', 'rand−base（>0 比例）'))
rng = np.random.default_rng(0); rows = []
for k in (1, 2, 4, 8, 16):
    subs = ([[s] for s in SEEDS] if k == 1 else [list(c) for c in itertools.combinations(SEEDS, 2)] if k == 2
            else [SEEDS] if k == 16 else [sorted(rng.choice(SEEDS, k, replace=False)) for _ in range(300)])
    v = {g: np.array([ric(P[g][s].mean(0)) for s in subs]) for g in GROUPS}
    for i, s in enumerate(subs): rows.append(dict(k=k, seeds=' '.join(map(str, s)), **{g: v[g][i] for g in GROUPS}))
    f = lambda x: '%.5f±%.5f' % (x.mean(), x.std(ddof=1) if len(x) > 1 else 0)
    d = lambda a, b: '%+.5f（%3.0f%%）' % ((v[a] - v[b]).mean(), 100 * ((v[a] - v[b]) > 0).mean())
    say('%-3d %-5d %-19s %-19s %-19s | %-24s %-24s %-24s' % (k, len(subs), f(v['base']), f(v['real']), f(v['rand']),
        d('real', 'rand'), d('real', 'base'), d('rand', 'base')))
pd.DataFrame(rows).to_csv('ens_compare%s.csv' % SUF, index=False)

say('\n=== 互不重叠种子分组的独立重复（每次随机划分 16 个种子）===')
for k, ngrp in ((8, 2), (4, 4)):
    allpos = {('real', 'rand'): 0, ('real', 'base'): 0, ('rand', 'base'): 0}; diffs = {c: [] for c in allpos}
    for _ in range(2000):
        perm = rng.permutation(SEEDS); grp = [perm[i * k:(i + 1) * k] for i in range(ngrp)]
        for (a, b) in allpos:
            dd = [ric(P[a][gs].mean(0)) - ric(P[b][gs].mean(0)) for gs in grp]
            diffs[(a, b)] += dd; allpos[(a, b)] += all(x > 0 for x in dd)
    for (a, b), n in allpos.items():
        say('  k=%d × %d 组：%s−%s 平均 %+.5f；%d 组全部 >0 的划分占 %.1f%%' % (k, ngrp, a, b, np.mean(diffs[(a, b)]), ngrp, 100 * n / 2000))

def dm_p(d, L=5):
    T = len(d); e = d - d.mean()
    lrv = e @ e / T + 2 * sum((1 - l / (L + 1)) * (e[l:] @ e[:-l]) / T for l in range(1, L + 1))
    return 2 * stats.norm.sf(abs(d.mean() / np.sqrt(lrv / T)))
say('\n=== k=16 集成之间逐日 DM-HAC（lag 5；模型层面，非方法层面）===')
E = {g: daily_ric(P[g].mean(0)) for g in GROUPS}
for a, b in (('real', 'rand'), ('real', 'base'), ('rand', 'base')):
    dd = E[a] - E[b]
    say('  %s−%s：逐日均值 %+.5f，更优天数 %d/%d，DM-HAC p=%.3g' % (a, b, dd.mean(), (dd > 0).sum(), len(dd), dm_p(dd)))
out.close()
