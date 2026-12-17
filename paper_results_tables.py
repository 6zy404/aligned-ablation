"""论文结果表（2026-09-23）：从原始结果文件直接生成 LaTeX，不手抄数字。每张表先与台账核对，不符即停止。
  paper/table_main.tex       表：各比较设计下的配对差值（两个股票池）—— 台账 #25 #26 #34 #39 #40 #44 #45 #47 #49 #51 #56
  paper/table_portfolio.tex  表：组合指标与成本敏感性 —— 台账 #36 #41 #42 #61（读 robust_metrics.csv）
  paper/table_subperiod.tex  表：分年度的配对差值 —— 台账 #42（读 robust_subperiod.csv）
  paper/table_daily.tex      表：逐日检验对「同方法不同种子」的误判率 —— 台账 #20 #50 #54
                             （读 review_fix_misjudge.csv、analyze_bootstrap_rates.csv 与 MASTER/r3_out/table7_intervals.csv）
2026-10-11 改为 611 天口径（测试段 2020-07-01..2022-12-30）：全部核对值换成 611 天台账值（只增不松）；主表加一行
  「固定分组 − 打乱图（两者都对齐）」（台账 #49 #56）；标题按修订说明 G6 / G9 改写；逐日检验表的 Wilson 区间换成种子同步自助区间
  （r3_table7.py，台账 #54），DM 零假设下真实水平与自助校准拒绝率各列 L=10、L=20 两行；p 值一律两位有效数字并保留末尾 0。
  619 天版本（旧核对值）见 paper/_bak_611_1011/paper_results_tables.py；本版在 619 天输入上会在开头的窗口检查处停止。
2026-10-12 第四轮修订（SPEC4）：只改标题，数字与核对不变。表 5、表 7 的计算规则与自助方法移到正文 §3（sec:portfolio-method、
  sec:tests），标题只留读表所需并引用该小节；表 4 去掉重复说明。改前版本见 paper/_bak_r4_1012/paper_results_tables.py。
2026-10-12 第五轮修订（SPEC5 3.1–3.3）：最大回撤含初始净值 1（paper_robust.py 同步改，台账 #61），CSI800 MASTER 的 MDD 核对值
  −.106 → −.1068；组合表表头 SR 改名 IR（信息比率），标题同步；主表标题中固定分组改为中性描述（去掉 persistent）。
  改前版本见 scripts_bak_r5_1012/paper_results_tables.py。
用法（Git Bash，在 MASTER/ 下）：先在 w611 中跑 review_fix.py、analyze_bootstrap.py，在 MASTER/ 下跑 r3_table7.py，然后
  cd w611 && PYTHONIOENCODING=utf-8 python ../paper_results_tables.py   （输出写入 w611/paper/）"""
import os
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = 'backup_server'
MINUS = '$-$'
BAD = []
def chk(item, what, got, want, tol):
    ok = abs(got - want) <= tol
    print('  %s %-4s %-40s 算得 %-11.5g 台账 %-11.5g' % ('OK ' if ok else '**不符**', item, what, got, want))
    if not ok: BAD.append(what)
def chkp(item, what, got, want):
    """2026-10-11：p 值按台账的精度核对——台账 p 值为两位有效数字，两者四舍五入到两位有效数字后必须相同。"""
    ok = ('%.1e' % got) == ('%.1e' % want)
    print('  %s %-4s %-40s 算得 %-11.3g 台账 %-11.2g' % ('OK ' if ok else '**不符**', item, what, got, want))
    if not ok: BAD.append(what)
def chk1(item, what, got, want):
    """2026-10-11：百分比按表中显示精度（一位小数）核对：算得的比例 ×100 与台账值格式化后必须相同。"""
    ok = ('%.1f' % (100 * got)) == ('%.1f' % want)
    print('  %s %-4s %-40s 算得 %-11.4g 台账 %-11.4g' % ('OK ' if ok else '**不符**', item, what, 100 * got, want))
    if not ok: BAD.append(what)
def rk(d, tag):
    return np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (R, d, tag, s)).RankIC.iloc[0]) for s in range(16)])
def sig(x, d=2):
    return ('%.' + str(d) + 'f') % x
def pfmt(p):
    if p < 1e-4:
        m, e = ('%.1e' % p).split('e')
        return '$%s\\times10^{%d}$' % (m, int(e))
    return '%#.2g' % p      # 2026-10-11：两位有效数字并保留末尾 0（0.010、1.0；修订说明 §0），原为 %.2g / %.2f
def num(x, d=2):
    s = ('%+.' + str(d) + 'f') % x
    return s.replace('-', MINUS) if x < 0 else s
def fx(x, d=2):
    """2026-10-11：不带正号的定点数；负数用 $-$（611 天上 CSI800 净 20bp 出现负值，原 %.2f 会印成连字符）。"""
    s = ('%.' + str(d) + 'f') % x
    return MINUS + s[1:] if s.startswith('-') else s

# ---------------- 窗口检查（2026-10-11）----------------
# 核对值已全部换成 611 天台账值；先确认当前目录是 611 天镜像（分年度表：2020 年 126 天，三年合计 611 天），否则停止。
SP = pd.read_csv('robust_subperiod.csv')
for U in ('csi300', 'csi800'):
    dd_ = SP[SP.universe == U].set_index('year').days
    if not (int(dd_.loc[2020]) == 126 and int(dd_.sum()) == 611):
        raise SystemExit('%s 输入不是 611 天口径（2020 年 %d 天，合计 %d 天）：请在 w611/ 中运行；619 天版本见 '
                         'paper/_bak_611_1011/paper_results_tables.py' % (U, int(dd_.loc[2020]), int(dd_.sum())))
assert os.path.isdir('paper'), '当前目录下没有 paper/（w611/paper/ 应已存在）'

# ---------------- 表：主结果 ----------------
print('=== 表 main ===')
ROWS = [  # (设计, 描述, 取数)
    ('Plain', 'Graph $-$ MASTER', lambda U, S: (S['graph'], S['base'])),
    ('Plain', 'Capacity $-$ MASTER', lambda U, S: (S['ffn'], S['base'])),
    ('Matched', 'Real $-$ permuted (perm.\\ 42)', lambda U, S: (S['graph'], S['r42'])),
    ('Matched', 'Real $-$ permuted (perm.\\ 1)', lambda U, S: (S['graph'], S['r1'])),
    ('Matched', 'Real $-$ permuted (perm.\\ 2)', lambda U, S: (S['graph'], S['r2'])),
    ('Matched', 'Demeaned inputs $-$ MASTER', lambda U, S: (S['dm'], S['base'])),        # 2026-09-29 台账 #51（同架构、同随机数消耗，天然配对）
    ('Aligned', 'Graph $-$ MASTER', lambda U, S: (S['graph_si'], S['base'])),
    ('Aligned', 'Permuted $-$ MASTER', lambda U, S: (S['rand_si'], S['base'])),
    ('Aligned', 'Capacity $-$ MASTER', lambda U, S: (S['ffn_si'], S['base'])),
    ('Aligned', 'Industry indicator $-$ MASTER', lambda U, S: (S['ind_si'], S['base'])),      # 2026-09-25 台账 #49
    ('Aligned', 'Fixed partition $-$ MASTER', lambda U, S: (S['fixed_si'], S['base'])),
    ('Aligned', 'Fixed partition $-$ permuted', lambda U, S: (S['fixed_si'], S['rand_si'])),  # 2026-10-11 台账 #49 #56：两个对齐组直接相比（修订说明 §4）
]
D = {}
for U, rb in (('csi300', 'results_B'), ('csi800', 'results_B800')):
    sfx = U[3:]
    D[U] = dict(base=rk('results_' + U, 'base'), graph=rk(rb, 'graph_gat'), r42=rk(rb, 'graph_gat_rand'),
                r1=rk('results_S' + sfx, 'graph_gat_rand1'), r2=rk('results_S' + sfx, 'graph_gat_rand2'),
                graph_si=rk('results_SI' + sfx, 'graph_gat_si'), rand_si=rk('results_SI' + sfx, 'graph_gat_rand_si'),
                ffn=rk('results_E' + sfx, 'base_ffn'), ffn_si=rk('results_E' + sfx, 'base_ffn_si'),
                ind_si=rk('results_X' + sfx, 'base_ind_si'), fixed_si=rk('results_X' + sfx, 'graph_gat_fixed_si'),
                dm=rk('results_D' + sfx, 'base_dm'))
STAT = {}
for U in D:
    for i, (dsg, nm, f) in enumerate(ROWS):
        a, b = f(U, D[U]); d = a - b
        STAT[(U, i)] = dict(m=d.mean(), sd=d.std(ddof=1), r=np.corrcoef(a, b)[0, 1], pos=int((d > 0).sum()),
                            p=stats.ttest_1samp(d, 0).pvalue, pw=stats.wilcoxon(d).pvalue)   # 2026-09-24 审稿自查：加 Wilcoxon 列（台账 #47）
# 2026-10-11：611 天台账值（619 旧值见冻结台账与备份脚本）。SD 为 None 的格台账未记差值 SD，不核对。
E = {  # (股票池, 行号): (均值, 差值 SD, 正数个数, 台账)
    ('csi300', 0): (.00301, .00719, 13, '#25'), ('csi800', 0): (.00247, .00600, 10, '#34'),
    ('csi300', 1): (.00086, .00637, 8, '#44'), ('csi800', 1): (-.00042, .00537, 8, '#45'),
    ('csi300', 2): (.00292, .00153, 16, '#26'), ('csi800', 2): (.00308, .00125, 16, '#34'),
    ('csi300', 3): (.00264, None, 16, '#39'), ('csi800', 3): (.00312, None, 16, '#39'),
    ('csi300', 4): (.00303, None, 16, '#39'), ('csi800', 4): (.00312, None, 16, '#39'),
    ('csi300', 5): (-.02850, .00488, 0, '#51'), ('csi800', 5): (-.01275, .00420, 0, '#51'),
    ('csi300', 6): (.00292, .00103, 16, '#40'), ('csi800', 6): (.00330, .00094, 16, '#40'),
    ('csi300', 7): (-.00022, .00062, 6, '#56'), ('csi800', 7): (-.00009, None, 8, '#40'),
    ('csi300', 8): (.00017, .00064, 13, '#44'), ('csi800', 8): (-.00018, .00062, 9, '#45'),
    ('csi300', 9): (-.00160, .00035, 0, '#49'), ('csi800', 9): (-.00076, .00036, 0, '#49'),
    ('csi300', 10): (.00009, .00063, 8, '#49'), ('csi800', 10): (-.00017, .00053, 6, '#49'),
    ('csi300', 11): (.00031, None, 12, '#56'), ('csi800', 11): (-.00008, None, 5, '#56'),
}
assert set(E) == set(STAT), '核对表与行数不一致'
for (U, i), (m, sd, pos, it) in E.items():
    st = STAT[(U, i)]
    chk(it, '%s 行%d 均值' % (U, i), st['m'], m, 5e-6)
    if sd is not None: chk(it, '%s 行%d 差值 SD' % (U, i), st['sd'], sd, 5e-6)
    chk(it, '%s 行%d 为正个数' % (U, i), st['pos'], pos, 0)
# 2026-10-11：同种子相关 r（台账三位小数）
for (U, i), (r, it) in {('csi300', 0): (-.285, '#40'), ('csi800', 0): (.511, '#40'), ('csi300', 1): (-.043, '#44'),
                        ('csi800', 1): (.530, '#45'), ('csi300', 2): (.942, '#26'), ('csi800', 2): (.984, '#34'),
                        ('csi300', 5): (.029, '#51'), ('csi800', 5): (.727, '#51'), ('csi300', 6): (.974, '#40'),
                        ('csi800', 6): (.983, '#40'), ('csi300', 8): (.991, '#44'), ('csi800', 8): (.993, '#45'),
                        ('csi300', 9): (.998, '#49'), ('csi800', 9): (.997, '#49'), ('csi300', 10): (.991, '#49'),
                        ('csi800', 10): (.995, '#49')}.items():
    chk(it, '%s 行%d 同种子相关' % (U, i), STAT[(U, i)]['r'], r, 5e-4)
chk('#47', 'csi300 行8 Wilcoxon p', STAT[('csi300', 8)]['pw'], .039, 5e-4)
# 2026-10-11：csi800 行8 的 Wilcoxon p 台账（#45 #47a #56）只记两位有效数字 0.56（精确值 0.5619），原 619 核对 .597±5e-4 无法沿用，
# 改为按台账精度核对（见 chkp）；台账补记三位后可改回 chk(..., 5e-4)。
# p 值（两位有效数字）：(股票池, 行号, 't' 或 'W'): (台账值, 台账)
PL = {('csi300', 0, 't'): (.11, '#25'), ('csi300', 0, 'W'): (.083, '#25'), ('csi800', 0, 't'): (.12, '#34'),
      ('csi300', 1, 't'): (.60, '#44'), ('csi800', 1, 't'): (.76, '#45'),
      ('csi300', 2, 't'): (1.5e-6, '#26'), ('csi300', 2, 'W'): (3.1e-5, '#26'),
      ('csi800', 2, 't'): (6.0e-8, '#34'), ('csi800', 2, 'W'): (3.1e-5, '#34'),
      ('csi300', 3, 't'): (4.8e-6, '#39'), ('csi800', 3, 't'): (7.5e-8, '#39'),
      ('csi300', 4, 't'): (1.6e-6, '#39'), ('csi800', 4, 't'): (8.2e-8, '#39'),
      ('csi300', 5, 't'): (3.2e-13, '#51'), ('csi300', 5, 'W'): (3.1e-5, '#51'), ('csi800', 5, 't'): (3.7e-9, '#51'),
      ('csi300', 6, 't'): (1.0e-8, '#40'), ('csi300', 6, 'W'): (3.1e-5, '#40'), ('csi800', 6, 't'): (5.1e-10, '#40'),
      ('csi300', 7, 't'): (.17, '#40'), ('csi300', 7, 'W'): (.23, '#47'), ('csi800', 7, 't'): (.48, '#40'),
      ('csi800', 7, 'W'): (.90, '#47'),
      ('csi300', 8, 't'): (.30, '#44'), ('csi800', 8, 't'): (.27, '#45'), ('csi800', 8, 'W'): (.56, '#47'),
      ('csi300', 9, 't'): (1.1e-11, '#49'), ('csi300', 9, 'W'): (3.1e-5, '#49'), ('csi800', 9, 't'): (4.1e-7, '#49'),
      ('csi300', 10, 't'): (.58, '#49'), ('csi300', 10, 'W'): (.60, '#49'), ('csi800', 10, 't'): (.21, '#49'),
      ('csi800', 10, 'W'): (.27, '#49'),
      ('csi300', 11, 't'): (.0087, '#49'), ('csi300', 11, 'W'): (.011, '#49'), ('csi800', 11, 't'): (.29, '#49')}
for (U, i, k), (p, it) in PL.items():
    chkp(it, '%s 行%d %s p' % (U, i, k), STAT[(U, i)]['p' if k == 't' else 'pw'], p)
if BAD: raise SystemExit('表 main 与台账不符：%s' % BAD)
tex = [r'% 自动生成：python paper_results_tables.py（611 天；与台账 #25 #26 #34 #39 #40 #44 #45 #47 #49 #51 #56 核对通过）',
       r'\begin{table}[t]', r'\centering', r'\scriptsize', r'\setlength{\tabcolsep}{1.5pt}',   # 15 列，footnotesize 会溢出 66pt；2pt 仍溢出 15pt
       # 2026-10-11 标题按修订说明 G6：三种设计都由种子固定同一数据顺序；对齐额外共享的是主干初值与随机数流，不再写「继承数据顺序」
       # 2026-10-12 第四轮（SPEC4）：合并「同一种子固定数据顺序」与 Plain 的重复说明；删去「Fixed partition − permuted」的自明解释；
       #   改写「hence paired by construction」，只说明去均值组为何列在 matched 下（与 MASTER 同架构）
       r'\caption{Paired RankIC differences under three comparison designs (16 seeds per arm, differences in units of $10^{-3}$). '
       r'In all three designs both arms are trained under the same seed, which fixes the data order. Plain: no further alignment. '
       r'Matched: both arms use the same graph-attention architecture, and the control permutes industry '
       r"labels within each day (three permutation seeds). Aligned: the extended model also inherits plain MASTER's initial "
       r'backbone weights and random-number streams (Section~\ref{sec:design}). Permuted: the graph branch fed the daily-permuted graph; '
       # 2026-10-12 第五轮（SPEC5 3.3）：固定分组改中性描述，去掉「persistent」（训练期持续性只部分恢复，见附录 app:fixed、台账 #59）
       r'Industry indicator: a gated industry-embedding branch without a graph; Fixed partition: the graph branch fed a random grouping '
       r"with the real group sizes, ordered by a fixed key of the stock code; it changes when the day's stock set or labels change "
       r'(Appendix~\ref{app:fixed}). '
       r"Demeaned inputs: MASTER fed stock features demeaned within industry each day; it keeps MASTER's architecture and is listed with the matched designs. "
       r'$\sigma_d$: standard deviation of the paired differences; $r$: per-seed correlation of the two arms; $+$: seeds with a positive difference; '
       r'$p_t$: two-sided paired $t$-test; $p_W$: Wilcoxon signed-rank test.}',
       r'\label{tab:main}', r'\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrrrcrrrrrr}', r'\toprule',   # 2026-09-25 加两行后 15 列超宽 20pt，整体缩放到行宽
       r'& & \multicolumn{6}{c}{CSI300} & & \multicolumn{6}{c}{CSI800} \\ \cmidrule(lr){3-8}\cmidrule(lr){10-15}',
       r'Design & Comparison & $\Delta$ & $\sigma_d$ & $r$ & $+$ & $p_t$ & $p_W$ & & $\Delta$ & $\sigma_d$ & $r$ & $+$ & $p_t$ & $p_W$ \\', r'\midrule']
prev = None
for i, (dsg, nm, _) in enumerate(ROWS):
    if prev is not None and dsg != prev: tex.append(r'\addlinespace')
    cells = []
    for U in ('csi300', 'csi800'):
        st = STAT[(U, i)]
        cells.append('%s & %s & %s & %d & %s & %s' % (num(1e3 * st['m']), sig(1e3 * st['sd']), num(st['r']), st['pos'], pfmt(st['p']), pfmt(st['pw'])))
    tex.append('%s & %s & %s & & %s \\\\' % (dsg if dsg != prev else '', nm, cells[0], cells[1]))
    prev = dsg
tex += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
open('paper/table_main.tex', 'w', encoding='utf-8').write('\n'.join(tex) + '\n')

# ---------------- 表：组合指标 ----------------
print('=== 表 portfolio ===')
M = pd.read_csv('robust_metrics.csv')
G = M.groupby(['universe', 'group']).mean(numeric_only=True)
# 2026-10-11：611 天台账值（相位 0，123 期；#36 #41 #42 #61）
for (U, g, k), (v, tol, it) in {
        ('csi300', 'base', 'ann'): (.2498, 5e-5, '#42'), ('csi300', 'real', 'ann'): (.2830, 5e-5, '#36'),
        ('csi300', 'rand', 'ann'): (.2553, 5e-5, '#36'), ('csi300', 'real_si', 'ann'): (.2734, 5e-5, '#42'),
        ('csi300', 'rand_si', 'ann'): (.2490, 5e-5, '#41'),
        ('csi800', 'base', 'ann'): (.1473, 5e-5, '#42'), ('csi800', 'real', 'ann'): (.1743, 5e-5, '#36'),
        ('csi800', 'rand', 'ann'): (.1503, 5e-5, '#36'), ('csi800', 'real_si', 'ann'): (.1764, 5e-5, '#42'),
        ('csi800', 'rand_si', 'ann'): (.1434, 5e-5, '#41'),
        ('csi300', 'base', 'net10'): (.1597, 5e-5, '#42'), ('csi300', 'base', 'net20'): (.0760, 5e-5, '#42'),
        ('csi300', 'real_si', 'net10'): (.1821, 5e-5, '#42'), ('csi300', 'real_si', 'net20'): (.0972, 5e-5, '#42'),
        ('csi800', 'base', 'net10'): (.0551, 5e-5, '#42'), ('csi800', 'base', 'net20'): (-.0298, 5e-5, '#42'),
        ('csi800', 'real_si', 'net10'): (.0824, 5e-5, '#42'), ('csi800', 'real_si', 'net20'): (-.0043, 5e-5, '#42'),
        ('csi300', 'base', 'tv'): (.743, 5e-4, '#42'), ('csi800', 'base', 'tv'): (.831, 5e-4, '#42'),
        ('csi300', 'real_si', 'tv'): (.739, 5e-4, '#42'), ('csi800', 'real_si', 'tv'): (.827, 5e-4, '#42'),
        ('csi300', 'base', 'shp'): (2.06, 5e-3, '#42'), ('csi800', 'base', 'shp'): (1.21, 5e-3, '#42'),
        ('csi300', 'real_si', 'shp'): (2.21, 5e-3, '#42'), ('csi800', 'real_si', 'shp'): (1.38, 5e-3, '#42'),
        ('csi800', 'base', 'dd'): (-.1068, 5e-4, '#61')}.items():   # 2026-10-12 SPEC5：MDD 含初始净值 1（旧口径 −.106）
    chk(it, '%s %s %s' % (U, g, k), G.loc[(U, g), k], v, tol)
if BAD: raise SystemExit('表 portfolio 与台账不符：%s' % BAD)
NAME = dict(base='MASTER', real='Graph model', rand='Permuted graph', real_si='Graph model (aligned)', rand_si='Permuted graph (aligned)')
tex = [r'% 自动生成：python paper_results_tables.py（611 天，相位 0；与台账 #36 #41 #42 #61 核对通过）',
       r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{3.5pt}',
       # 2026-10-11 标题按修订说明 G9 / §4：持有口径、第 5 天零超额、SR 不扣无风险利率、MDD / TO / Net 的起算方式、起点相位
       # 2026-10-12 第四轮（SPEC4）：标题只留核心交易约定与列定义，计算规则（年化 252/5、SR 公式、MDD / TO 起算、首次买入按双边计费、
       #   缺失收益按股票池均值、不模拟涨跌停与停牌）移到 §3 组合方法小节（sec:portfolio-method）；删去「which on average understates the result」
       r'\caption{Portfolio view (approximate), means over 16 seeds. On every fifth trading day $t$ from the first test day '
       r'(123 rebalances), the 30 highest-scored stocks (scores after the close of $t$) are bought at the close of $t+1$, '
       r'equally weighted, and held to the next rebalance. Excess return is measured against the equal-weighted universe over the four '
       r'days the label covers, with the fifth day of each holding period at zero excess. Ann.: annualised excess return; IR: information '
       r'ratio, the annualised mean of the excess return over its standard deviation; MDD: maximum drawdown of cumulative excess; TO: one-sided '
       r'turnover per rebalance; Net: annualised excess after the given cost per side. Section~\ref{sec:portfolio-method} gives '
       # 2026-10-13：组合细节第六轮移到附录 D（app:portfolio），表注引用随之改
       r'the computation rules; the levels depend on the day the rebalancing cycle starts (Appendix~\ref{app:portfolio}).}',
       r'\label{tab:portfolio}', r'\begin{tabular}{lrrrrrr}', r'\toprule',
       r'Arm & Ann.\ (\%) & IR & MDD (\%) & TO (\%) & Net 10bp & Net 20bp \\', r'\midrule']   # 2026-10-12 SPEC5 3.2：SR 改名 IR
for U, lab in (('csi300', 'CSI300'), ('csi800', 'CSI800')):
    tex.append(r'\multicolumn{7}{l}{\emph{%s}} \\' % lab)
    for g in ('base', 'real', 'rand', 'real_si', 'rand_si'):
        x = G.loc[(U, g)]
        tex.append('%s & %s & %s & %s & %s & %s & %s \\\\' % (   # 2026-10-11：负值统一用 $-$（fx）
            NAME[g], fx(100 * x.ann), fx(x.shp), num(100 * x.dd, 1), fx(100 * x.tv, 1), fx(100 * x.net10), fx(100 * x.net20)))
    if U == 'csi300': tex.append(r'\addlinespace')
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('paper/table_portfolio.tex', 'w', encoding='utf-8').write('\n'.join(tex) + '\n')

# ---------------- 表：分年度 ----------------
print('=== 表 subperiod ===')
g3 = SP.set_index(['universe', 'year'])
# 2026-10-11：611 天台账值（#42）。RankIC 差（5 位小数）、年化超额差（百分点，2 位小数）与两个 p 值（两位有效数字）
for (U, y), (dr, pr, da, pa) in {
        ('csi300', 2020): (.00330, 4.8e-5, .0001, 1.0), ('csi300', 2021): (-.00230, 8.3e-5, .0131, .31),
        ('csi300', 2022): (.00795, 2.7e-10, .0376, .014),
        ('csi800', 2020): (-.00081, .056, -.0394, .073), ('csi800', 2021): (.00309, 1.2e-7, .0332, .060),
        ('csi800', 2022): (.00565, 2.3e-11, .0085, .57)}.items():
    x = g3.loc[(U, y)]
    chk('#42', '%s %d RankIC 差' % (U, y), x.d_ric, dr, 5e-6)
    chkp('#42', '%s %d RankIC 差 p' % (U, y), x.d_ric_p, pr)
    chk('#42', '%s %d 年化超额差' % (U, y), x.d_ann, da, 5e-5)
    chkp('#42', '%s %d 年化超额差 p' % (U, y), x.d_ann_p, pa)
chk('#42', 'csi300 2020 天数', g3.loc[('csi300', 2020), 'days'], 126, 0)
if BAD: raise SystemExit('表 subperiod 与台账不符：%s' % BAD)
tex = [r'% 自动生成：python paper_results_tables.py（611 天；与台账 #42 核对通过）',
       r'\begin{table}[t]', r'\centering', r'\small',
       # 2026-10-11：2020 年自 7 月 1 日起；年化超额差的口径同组合表，各年从当年首个测试日重新起算调仓（paper_robust.py sel[::STEP]）
       r'\caption{Aligned comparison (graph model $-$ MASTER) split by calendar year. $\Delta$: mean over seeds of the difference in average daily '
       r'RankIC within the year ($10^{-3}$); Ann.: difference in annualised excess return (percentage points), computed as in '
       r"Table~\ref{tab:portfolio} with the rebalancing cycle restarted on each year's first test day; $p$: paired $t$-test "
       r'over 16 seeds. 2020 covers 1 July to 31 December. The sign of the CSI800 2020 cell depends on the exact start of the window '
       r'(Section~\ref{sec:time}).}',
       r'\label{tab:subperiod}', r'\begin{tabular}{llrrrrr}', r'\toprule',
       r'Universe & Year & Days & $\Delta$ & $p$ & Ann.\ (pp) & $p$ \\', r'\midrule']
for U, lab in (('csi300', 'CSI300'), ('csi800', 'CSI800')):
    for j, y in enumerate((2020, 2021, 2022)):
        x = g3.loc[(U, y)]
        tex.append('%s & %d & %d & %s & %s & %s & %s \\\\' % (lab if j == 0 else '', y, x.days, num(1e3 * x.d_ric),
                   pfmt(x.d_ric_p), num(100 * x.d_ann), pfmt(x.d_ann_p)))
    if U == 'csi300': tex.append(r'\addlinespace')
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('paper/table_subperiod.tex', 'w', encoding='utf-8').write('\n'.join(tex) + '\n')

# ---------------- 表：逐日检验误判率 ----------------
print('=== 表 daily ===')
DM = pd.read_csv('review_fix_misjudge.csv').set_index(['universe', 'metric', 'test'])
BS = pd.read_csv('analyze_bootstrap_rates.csv').set_index(['universe', 'metric', 'L'])
# 2026-10-11：种子层面 95% 区间（种子同步自助，B=10000；台账 #54）取代 Wilson 区间（840 对不独立，每个种子进入 15 对）
IV = pd.read_csv(os.path.join(HERE, 'r3_out', 'table7_intervals.csv')).set_index(['universe', 'metric', 'row'])
COLS = [(U, met) for U in ('csi300', 'csi800') for met in ('IC', 'RIC')]
# 两处来源的比例必须逐位一致（同一批 w611/D_pairs.csv 与 analyze_bootstrap_rates.csv），否则输入不同步，停止
for U, met in COLS:
    for t_rf, t_iv in (('朴素 t', 'Daily t'), ('Wilcoxon', 'Wilcoxon'), ('DM-HAC(5)', 'DM-HAC(5) raw')):
        assert abs(DM.loc[(U, met, t_rf), 'rate'] - IV.loc[(U, met, t_iv), 'rate']) < 1e-12, (U, met, t_rf)
        assert int(DM.loc[(U, met, t_rf), 'n']) == 840, (U, met, t_rf)
    for L in (10, 20):
        assert abs(BS.loc[(U, met, L), 'dm_true_size'] - IV.loc[(U, met, 'DM size under null, L=%d' % L), 'rate']) < 1e-12, (U, met, L)
        assert abs(BS.loc[(U, met, L), 'boot_reject'] - IV.loc[(U, met, 'DM bootstrap-calibrated, L=%d' % L), 'rate']) < 1e-12, (U, met, L)
# 台账 #20：拒绝比例（%，两位小数）
for (U, met), vals in {('csi300', 'IC'): (28.69, 28.21, 7.26), ('csi300', 'RIC'): (31.07, 30.24, 8.10),
                       ('csi800', 'IC'): (22.98, 25.12, 7.38), ('csi800', 'RIC'): (40.12, 36.67, 15.95)}.items():
    for t_rf, v in zip(('朴素 t', 'Wilcoxon', 'DM-HAC(5)'), vals):
        chk('#20', '%s %s %s 误判率' % (U, met, t_rf), DM.loc[(U, met, t_rf), 'rate'], v / 100, 5e-5)
# 台账 #54：点估计 [区间]（%，一位小数），列序 CSI300 IC / CSI300 RankIC / CSI800 IC / CSI800 RankIC
LED54 = {'Daily t': [(28.7, 21.2, 36.3), (31.1, 20.9, 41.7), (23.0, 14.0, 32.1), (40.1, 33.1, 46.6)],
         'Wilcoxon': [(28.2, 20.2, 36.1), (30.2, 21.5, 39.4), (25.1, 16.7, 33.6), (36.7, 29.3, 43.1)],
         'DM-HAC(5) raw': [(7.3, 3.1, 12.4), (8.1, 2.4, 15.8), (7.4, 2.4, 14.0), (16.0, 10.7, 21.6)],
         'DM bootstrap-calibrated, L=10': [(4.5, 1.5, 8.5), (5.1, 1.3, 10.4), (5.7, 1.1, 11.3), (11.3, 6.9, 15.7)],
         'DM bootstrap-calibrated, L=20': [(5.7, 2.0, 10.4), (6.9, 2.3, 13.3), (6.2, 1.5, 11.8), (12.9, 8.2, 18.0)]}
for row, vals in LED54.items():
    for (U, met), (v, lo, hi) in zip(COLS, vals):
        x = IV.loc[(U, met, row)]
        chk1('#54', '%s %s %s' % (U, met, row), x.rate, v)
        chk1('#54', '%s %s %s 下界' % (U, met, row), x.boot_lo, lo)
        chk1('#54', '%s %s %s 上界' % (U, met, row), x.boot_hi, hi)
# 台账 #50 #54：DM 在零假设下的真实水平（%，一位小数）
for L, vals in ((10, (7.0, 6.9, 7.1, 7.2)), (20, (6.2, 6.2, 6.3, 6.3))):
    for (U, met), v in zip(COLS, vals):
        chk1('#50', '%s %s DM 真实水平 L=%d' % (U, met, L), BS.loc[(U, met, L), 'dm_true_size'], v)
if BAD: raise SystemExit('表 daily 与台账不符：%s' % BAD)
TN = [('Daily t', 'Daily $t$'), ('Wilcoxon', 'Daily Wilcoxon'), ('DM-HAC(5) raw', 'DM with HAC (lag 5)')]
tex = [r'% 自动生成：python paper_results_tables.py（611 天；与台账 #20 #50 #54 核对通过）',
       r'\begin{table}[t]', r'\centering', r'\small', r'\setlength{\tabcolsep}{4pt}',
       # 2026-10-11 标题：611 天；区间改为种子层面（以本测试窗口为条件），说明二项区间为何不成立；自助行列出 L=10 与 L=20
       # 2026-10-12 第四轮（SPEC4）：标题只留读表所需（检验对象、840 对、括号含义、以测试窗口为条件、L 的含义）并指向 §3.4（sec:tests）；
       #   种子同步自助的做法（有放回抽 16 个种子、七个配置同一抽样、去掉同一种子两份拷贝的对、10000 次）、二项 / Wilson 区间为何不成立
       #   （每个种子进入 15 对）、分块自助的 999 次与去均值序列，移到 §3.4
       # 2026-10-12 核查：括号区间写明是自助区间，末句「both bootstraps」才有两个所指
       r'\caption{Share of same-method, different-seed pairs declared significantly different at the nominal 5\% level when a single pair of '
       r'models is tested on its 611 daily IC or RankIC values (840 pairs per universe and metric: 7 configurations $\times$ 120 seed pairs). '
       r'Brackets: seed-level 95\% bootstrap intervals, conditional on this test window. The size rows give the rejection rate of the DM test when '
       r'the mean difference is zero and the daily dependence is kept (circular block bootstrap with blocks of $L$ days). The calibrated '
       r'rows give the share of pairs rejected when the DM test is calibrated against that bootstrap distribution. '
       r'Section~\ref{sec:tests} describes both bootstraps.}',
       r'\label{tab:daily}', r'\begin{tabular}{lcccc}', r'\toprule',
       r'& \multicolumn{2}{c}{CSI300} & \multicolumn{2}{c}{CSI800} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}',
       r'Test & IC & RankIC & IC & RankIC \\', r'\midrule']
def cell(row, U, met):
    x = IV.loc[(U, met, row)]
    return '%.1f [%.1f, %.1f]' % (100 * x.rate, 100 * x.boot_lo, 100 * x.boot_hi)
for key, lab in TN:
    tex.append('%s & %s \\\\' % (lab, ' & '.join(cell(key, U, met) for U, met in COLS)))
# 2026-09-29 台账 #50：分块自助——DM-HAC 在零假设下的真实水平（不加区间：主要不确定性来自块长，#54），以及自助校准后的拒绝率
# 2026-10-11：L=10 与 L=20 各一行；校准行的区间为种子层面区间（#54）
tex.append(r'\addlinespace')
for L in (10, 20):
    tex.append('DM size under the null, $L=%d$ & %s \\\\' % (L, ' & '.join('%.1f' % (100 * BS.loc[(U, met, L), 'dm_true_size']) for U, met in COLS)))
for L in (10, 20):
    tex.append('DM, bootstrap-calibrated, $L=%d$ & %s \\\\' % (L, ' & '.join(cell('DM bootstrap-calibrated, L=%d' % L, U, met) for U, met in COLS)))
tex += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open('paper/table_daily.tex', 'w', encoding='utf-8').write('\n'.join(tex) + '\n')
print('\n全部核对通过；写入 paper/table_main.tex、table_portfolio.tex、table_subperiod.tex、table_daily.tex')
