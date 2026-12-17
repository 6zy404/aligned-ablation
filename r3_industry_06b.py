"""第三轮审稿 06b：去均值输入组与机制解释的边界 —— 平移不变的行业内 Spearman 与去均值代价，611 天复算（只用 CPU）。

目的：移植 内部复核记录 的第（1）部分（挑战者的最终依据）：
  行业内 Spearman = 每天在每个申万一级行业内分别给预测和标签取平均秩、组内中心化，只用有效标签数 ≥3 的组，
  把各组合并后求相关，再对天取平均。给预测加任何行业层面的平移（例如 p + λ·当日同行业均值）都不改变它；
  本脚本对 base 与真实图_si 用 λ = 1 与 λ = −0.5 实测核对这一点。
  六组：base（MASTER）、base_dm（行业去均值输入）、graph_gat_si（对齐真实图）、graph_gat_rand_si（对齐打乱图）、
  base_ind_si（对齐行业指示）、graph_gat_fixed_si（对齐固定分组）；各组 − MASTER（以及真实图_si − 打乱图_si）
  给出均值、为正种子数、种子层面 t 检验 p。
  另给去均值代价（base_dm − base 的 RankIC）及其与对齐图增益（graph_gat_si − base）之比（论文原写“十倍”）。
  p06b_adv_analyze.py 第（2）部分的验证集池化探针需要验证集推理，与测试窗口无关，不在本脚本；
  p06b_decomp.py 的行业间 / 行业内分解有归一化假象（见 tasks/review3_digest.txt 06b CHALLENGE），不移植。
输入：preds/{U}_{tag}.npz 与 *_daily.csv（六组，16 个种子）；industry_raw.csv（按计入日期取一级行业）；
      w611/backup_server/results_*（611 天 RankIC，核对用）。
窗口：611 天（2020-07-01..2022-12-30）；末尾另有 619 天对照，只用于核对是否复现核查者 p06b_adv_output.txt 的数字，不入论文。
输出：r3_out/industry_06b_output.txt；r3_out/industry_06b_seeds.csv（611 天逐种子的 RankIC 与行业内 Spearman）。
用法（在 MASTER/ 下）：python r3_industry_06b.py
"""
import os, sys
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from industry_graph import IndustryGraph
import r3_industry_common as C

out, say = C.open_out('industry_06b')
ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)
TAGS = ['base', 'base_dm', 'graph_gat_si', 'graph_gat_rand_si', 'base_ind_si', 'graph_gat_fixed_si']
NAME = dict(base='MASTER', base_dm='去均值', graph_gat_si='真实图_si', graph_gat_rand_si='打乱图_si',
            base_ind_si='行业指示_si', graph_gat_fixed_si='固定分组_si')
REC = dict(base='results_%s/base_%d.csv', base_dm='results_D%s/base_dm_%d.csv', graph_gat_si='results_SI%s/graph_gat_si_%d.csv',
           graph_gat_rand_si='results_SI%s/graph_gat_rand_si_%d.csv', base_ind_si='results_X%s/base_ind_si_%d.csv',
           graph_gat_fixed_si='results_X%s/graph_gat_fixed_si_%d.csv')
PAIRS = [(t, 'base') for t in TAGS[1:]] + [('graph_gat_si', 'graph_gat_rand_si')]
rows = []


def report(U, R, W, sl, label):
    say('\n--- %s %s（天数 %d）---' % (U, label, sl.stop - sl.start))
    r = {t: R[t][:, sl].mean(1) for t in TAGS}
    w = {t: W[t][:, sl].mean(1) for t in TAGS}
    say('RankIC 均值（16 个种子）：' + ' | '.join('%s %.5f' % (NAME[t], r[t].mean()) for t in TAGS))
    say('行业内 Spearman（平移不变）均值：' + ' | '.join('%s %.5f' % (NAME[t], w[t].mean()) for t in TAGS))
    say('配对差（n=16）：行业内 Spearman ｜ RankIC')
    for a, b in PAIRS:
        say('  %-10s − %-8s 行业内 %s ｜ RankIC %s' % (NAME[a], NAME[b], C.seed_stat(w[a] - w[b]), C.seed_stat(r[a] - r[b])))
    cost = r['base_dm'] - r['base']; gain = r['graph_gat_si'] - r['base']; g2 = r['graph_gat_si'] - r['graph_gat_rand_si']
    say('去均值代价（去均值 − MASTER 的 RankIC）%+.5f；对齐图增益（真实图_si − MASTER）%+.5f；代价 / 增益 = %.1f 倍'
        % (cost.mean(), gain.mean(), -cost.mean() / gain.mean()))
    say('  （参考：以真实图_si − 打乱图_si %+.5f 为分母时 = %.1f 倍）' % (g2.mean(), -cost.mean() / g2.mean()))
    return r, w


for U in ('csi300', 'csi800'):
    u3 = U[3:]
    say('\n==================== %s ====================' % U)
    S = C.load_store(U, TAGS)
    i0, dates, cut, day, y = S['i0'], S['dates'], S['cut'], S['day'], S['labels']
    lab = C.day_labels(ig, S['inst'], dates, cut)
    ctx = C.RicCtx(y, day, C.N619)
    wc = C.WithinCtx(y, day, lab, C.N619)
    nunk = sum(l is None for l in lab)
    say('无行业标签的股票日 %d；参与行业内 Spearman 的（有效标签且所在组 ≥3 只）占有效股票日 %.4f（611 天 %.4f）' % (
        nunk, wc.keep.mean(), wc.keep[wc.d >= i0].mean()))
    R, W = {}, {}
    for t in TAGS:
        R[t] = np.array([ctx.ric(S['P'][t][s]) for s in range(16)])
        W[t] = np.array([wc.within(S['P'][t][s]) for s in range(16)])
        dc = pd.read_csv('preds/%s_%s_daily.csv' % (U, t)).sort_values(['seed', 'day'])
        mx = np.abs(dc.RIC.to_numpy().reshape(16, C.N619) - R[t]).max()
        rec = np.array([float(pd.read_csv('w611/backup_server/' + REC[t] % (U if t == 'base' else u3, s)).RankIC.iloc[0]) for s in range(16)])
        mr = np.abs(R[t][:, i0:].mean(1) - rec).max()
        say('核对 %-18s 逐日 RankIC 与 *_daily.csv 最大差 %.1e；611 天均值与 w611 结果文件最大差 %.1e' % (t, mx, mr))
        assert mx < 1e-9 and mr < 1e-6
    # 平移不变性实测：加行业均值平移后，逐日值应逐位不变（浮点下至多 1e-12）
    for t in ('base', 'graph_gat_si'):
        for lam in (1.0, -0.5):
            dmax = max(np.abs(wc.within(S['P'][t][s], lam=lam) - W[t][s]).max() for s in range(16))
            say('平移不变性：%s 预测加 %+.1f × 当日同行业均值后，行业内 Spearman 逐日最大变化 %.1e' % (NAME[t], lam, dmax))
            assert dmax < 1e-12
    r6, w6 = report(U, R, W, slice(i0, C.N619), '611 天')
    for t in TAGS:
        for s in range(16):
            rows.append(dict(universe=U, tag=t, seed=s, RankIC=r6[t][s], within=w6[t][s]))
    say('\n##### %s 619 天对照（2020-06-17 起；只用于核对是否复现核查者 p06b_adv_output.txt，不入论文） #####' % U)
    report(U, R, W, slice(0, C.N619), '619 天')
pd.DataFrame(rows).to_csv(os.path.join(C.OUTDIR, 'industry_06b_seeds.csv'), index=False)
out.close()
