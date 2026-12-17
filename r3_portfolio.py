"""第三份审阅意见 07：收益标签与组合持有期口径（2026-10-10）。
目的：把核查者的临时脚本（内部复核记录 的相位部分、p07v_missing.py，均为 619 天）合并为落盘脚本，
在发布方定义的测试段 2020-07-01..2022-12-30（611 天）上重算；口径与 paper_robust.py 完全相同（逐期先在当天全部股票里
选前 30 只，再看收益；选中后收益缺失的默认按全池均值计，即零超额）。CSI300、CSI800 两池分别给出：
  一、起点（相位）敏感性：每 5 个交易日调仓一次，起点取测试段第 0..4 天（相位 0 = 2020-07-01，123 期；相位 1–4 各 122 期）。
      每个相位：MASTER 年化超额、扣 10 / 20bp 后的净超额（16 种子均值），五组年化超额；
      配对差（逐种子，n=16）：对齐 真实图_si − MASTER、朴素 真实图 − 打乱图、对齐 真实图_si − 打乱图_si，
      各给年化超额、净 10bp、净 20bp 的均值（pp）、为正种子数、单样本 t 检验 p；
      以及 5 个相位的平均（每个种子先对 5 个相位取平均，再做配对 t）。
  二、缺失收益替代敏感性（相位 0，123 期）：每个种子在 123 期 × 30 只里选中标签缺失股票的次数（均值、范围）；
      缺失收益分别按全池均值（论文口径，零超额）、−10%、当天标签的第 5 百分位计时的年化超额，
      以及三组配对差在各替代口径下的均值、为正种子数、t p。
  三、口径说明（见输出开头）：t 日收盘后打分，t+1 日收盘等权买入前 30 只，持有到下一次调仓即 t+6 日收盘；
      收益只在标签覆盖的 4 天（t+1 收盘到 t+5 收盘）上计量，第 5 天（t+5 收盘到 t+6 收盘）按零超额计。
  不计算从 ROC5 反推日收益得到的「真持有 5 天」水平（不进论文）。
核对：相位 0 的逐种子指标必须与 w611/robust_metrics.csv（paper_robust.py 在 611 天上的输出）一致（最大差 < 1e-12）；
      619 天对照块的相位 0 必须与 MASTER/robust_metrics.csv 一致。
输入：w611/ens_compare{,_csi800}_preds.npz（base/real/rand）、w611/ens_si{,_csi800}_preds.npz（real_si/rand_si），
      均含 labels、cut [612]、dates [611]、inst；断言 611 天、首日 2020-07-01。
      619 天对照块另读 MASTER/ens_compare{,_csi800}_preds.npz、ens_si{,_csi800}_preds.npz 与 data/opensource/{U}_dl_test.pkl 的索引。
窗口：默认 611 天；619 天只出现在单独标注的对照块（只供核对与脚注，不进正文）。
输出：r3_out/portfolio_output.txt；r3_out/portfolio_phase.csv（逐池逐组逐种子逐相位指标，611 与 619）；
      r3_out/portfolio_missing.csv（相位 0 逐池逐组逐种子的缺失次数与各替代口径年化超额，611）。
用法：在 MASTER/ 下运行 python r3_portfolio.py（只用 CPU，约 1–2 分钟）。
2026-10-12 第五轮（SPEC5 3.1，台账 #61）：最大回撤改为含初始净值 1，与 paper_robust.py 同步；因此运行前须先在 w611/ 与 MASTER/
  下各跑一次新版 paper_robust.py（分别生成 611 天与 619 天的 robust_metrics.csv），否则相位 0 的 1e-12 核对会在 dd 上失败。
  第 5 天零超额的说明改为「偏差方向与大小无法从公开数据判定」（原「偏保守」）。改前版本见 scripts_bak_r5_1012/r3_portfolio.py。"""
import os, sys, pickle
import numpy as np, pandas as pd
from scipy import stats

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
K, STEP = 30, 5
PY = 252 / STEP
GROUPS = ('base', 'real', 'rand', 'real_si', 'rand_si')
NAME = {'base': 'MASTER', 'real': '真实图', 'rand': '打乱图', 'real_si': '真实图_si', 'rand_si': '打乱图_si'}
PAIRS = (('real_si', 'base'), ('real', 'rand'), ('real_si', 'rand_si'))
SUBS = ('mean', 'neg10', 'p05')
SUBNAME = {'mean': '全池均值（论文口径，零超额）', 'neg10': '−10%', 'p05': '当天第 5 百分位'}
os.makedirs('r3_out', exist_ok=True)
out = open('r3_out/portfolio_output.txt', 'w', encoding='utf-8')
def say(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()


def load(U, win):
    """读预测与标签；win=611 读 w611/ 的 npz（自带 dates/inst），win=619 读 MASTER/ 原 npz、代码取自测试 pickle 索引。"""
    SUF = '' if U == 'csi300' else '_' + U
    base = 'w611/' if win == 611 else ''
    z1, z2 = np.load('%sens_compare%s_preds.npz' % (base, SUF)), np.load('%sens_si%s_preds.npz' % (base, SUF))
    labels, cut = z1['labels'], z1['cut']
    assert np.array_equal(cut, z2['cut']) and np.array_equal(np.isnan(labels), np.isnan(z2['labels']))
    if win == 611:
        dates = np.asarray(z1['dates'])
        assert len(dates) == 611 and dates[0] == '2020-07-01' and dates[-1] == '2022-12-30' and len(cut) == 612, (len(dates), dates[0])
        assert np.array_equal(dates, z2['dates']) and np.array_equal(z1['inst'], z2['inst'])
        insts = np.asarray(z1['inst'])
    else:
        assert 'dates' not in z1.files and len(cut) == 620, '619 天对照块应读 MASTER/ 下的原 npz'
        idx = pickle.load(open('data/opensource/%s_dl_test.pkl' % U, 'rb')).get_index()
        insts = np.asarray(idx.get_level_values('instrument'))
        dts = pd.to_datetime(np.asarray(idx.get_level_values('datetime')))
        dates = np.array([str(dts[a].date()) for a in cut[:-1]])
        assert dates[0] == '2020-06-17' and dates[8] == '2020-07-01', dates[:9]
    assert len(insts) == len(labels)
    P = {g: (z1[g] if g in z1.files else z2[g]) for g in GROUPS}
    return labels, cut, insts, dates, P


def daily(labels, cut, insts, pred):
    """逐天：前 K 只的持仓集合、各替代口径下的超额、选中缺失只数。与 paper_robust.series 同一算法（先选后看收益）。"""
    nd = len(cut) - 1
    # 标签是 float32，paper_robust 的每期超额也是 float32 数组（累乘、均值都在 float32 上算）；这里同样存 float32，才能逐位复现
    ex = {k: np.full(nd, np.nan, dtype=np.float32) for k in SUBS}; nmiss = np.zeros(nd, int); sets = []
    for i in range(nd):
        a, b = cut[i], cut[i + 1]
        y, p, ins = labels[a:b], pred[a:b], insts[a:b]
        top = np.argsort(-p)[:K]
        sets.append(frozenset(ins[top]))
        assert not np.isnan(y).all()   # 测试段内没有整天标签缺失的日子
        mu = np.nanmean(y); yt = y[top]; miss = np.isnan(yt)
        nmiss[i] = int(miss.sum())
        for k, v in (('mean', mu), ('neg10', -0.10), ('p05', np.nanpercentile(y, 5))):
            ex[k][i] = np.where(miss, v, yt).mean() - mu
    return ex, nmiss, sets


def metrics(ex_d, sets, off, sub='mean'):
    """相位 off：取第 off, off+5, ... 天调仓。返回年化超额、夏普、最大回撤、平均单边换手（第 2 期起）、净 10/20bp、期数。
    换手只计被替换的股票（保留的股票连续持有），首期记 1.0（建仓按完整一次买卖扣费），与 paper_robust.metrics 相同。"""
    idx = list(range(off, len(ex_d[sub]), STEP))
    ex = ex_d[sub][idx]; tv, prev = [], None
    for i in idx:
        cur = sets[i]; tv.append(1.0 if prev is None else len(cur - prev) / K); prev = cur
    tv = np.array(tv); n = len(ex)
    # 2026-10-12 第五轮（SPEC5 3.1，台账 #61）：最大回撤含初始净值 1，写法与 paper_robust.metrics 完全相同（619 / 611 两块的 1e-12 核对照旧成立）
    eq = np.concatenate(([1.0], np.cumprod(1 + ex)))
    r = dict(n=n, ann=float(np.prod(1 + ex) ** (PY / n) - 1),
             shp=float(ex.mean() / ex.std(ddof=1) * np.sqrt(PY)),
             dd=float((eq / np.maximum.accumulate(eq) - 1).min()),
             tv=float(tv[1:].mean()))
    for bps in (10, 20):   # 先减成本（float64）再加 1，运算顺序与 paper_robust 相同
        e2 = ex - 2 * (bps / 1e4) * tv
        r['net%d' % bps] = float(np.prod(1 + e2) ** (PY / n) - 1)
    return r


def ptest(d):
    d = np.asarray(d, float)
    return d.mean(), int((d > 0).sum()), float(stats.ttest_1samp(d, 0).pvalue)


say('第三份审阅意见 07：组合口径的起点（相位）敏感性与缺失收益替代敏感性（611 天，2020-07-01..2022-12-30）')
say('')
say('口径（与 paper_robust.py / 表 5 完全相同）：')
say('  · 每 5 个交易日调仓一次。t 日收盘后按模型打分，前 30 只在 t+1 日收盘等权买入（换掉上一期组合中被替换的股票），')
say('    持有到下一次调仓，即 t+6 日收盘（下一期在 t+5 日收盘后打分、t+6 日收盘换仓）。')
say('  · 标签 = (c_{t+5} − c_{t+1}) / c_{t+1}，只覆盖持有期的前 4 天（t+1 收盘到 t+5 收盘）；每期超额 = 30 只的平均标签 − 当天全池平均标签；')
say('    持有期第 5 天（t+5 收盘到 t+6 收盘）不在任何标签里，按零超额计；由此产生的偏差方向与大小无法从公开数据判定。')
say('  · 年化：每期超额累乘，按每年 252/5 期年化；夏普（论文表头改称信息比率 IR）= 每期超额均值 / 标准差 × √(252/5)（超额相对等权全池，不扣无风险利率）；')
say('    最大回撤按每 5 天一个点的累乘超额计，MDD 含初始净值 1；换手 = 被替换股票数 / 30（单边，第 2 期起平均）；')
say('    净超额 = 每期超额 − 2 × 单边成本 × 换手，首期按完整一次买卖扣费（换手记 1.0）。')
say('  · 选股不看未来：先在当天全部股票里选前 30 只，选中后标签缺失的默认按全池均值计（零超额）。')
say('  · 测试段第 0 天为 2020-07-01（发布方声明的起点）；611 天的相位 o 对应原 619 天网格的相位 (o+3) mod 5（相差 8 天）。')

phase_rows, miss_rows = [], []
for WIN in (611, 619):
    if WIN == 619:
        say('\n' + '#' * 100)
        say('【619 天对照块（2020-06-17..2022-12-30，含 8 个回看补齐日）：只供核对与脚注，不进正文，不得与 611 天数字混用】')
        say('#' * 100)
    for U in ('csi300', 'csi800'):
        labels, cut, insts, dates, P = load(U, WIN)
        nd = len(cut) - 1
        say('\n==================== %s（%d 天：%s → %s）====================' % (U, nd, dates[0], dates[-1]))
        M, NM = {}, {}
        for g in GROUPS:
            for s in range(16):
                ex_d, nmiss, sets = daily(labels, cut, insts, P[g][s])
                for off in range(STEP):
                    r = metrics(ex_d, sets, off)
                    M[(g, s, off)] = r
                    phase_rows.append(dict(window=WIN, universe=U, group=g, seed=s, phase=off,
                                           first_day=dates[off], **r))
                if WIN == 611:
                    pk = list(range(0, nd, STEP))
                    NM[(g, s)] = int(nmiss[pk].sum())
                    rr = {k: metrics(ex_d, sets, 0, k)['ann'] for k in SUBS}
                    M[(g, s, 'sub')] = rr
                    miss_rows.append(dict(universe=U, group=g, seed=s, n_rebal=len(pk), n_missing_picks=NM[(g, s)],
                                          **{'ann_' + k: rr[k] for k in SUBS}))
        # 核对：相位 0 与 paper_robust 的逐种子输出一致
        rm = pd.read_csv('w611/robust_metrics.csv' if WIN == 611 else 'robust_metrics.csv')
        rm = rm[rm.universe == U].set_index(['group', 'seed'])
        mx = max(abs(M[(g, s, 0)][k] - rm.loc[(g, s), k]) for g in GROUPS for s in range(16)
                 for k in ('ann', 'shp', 'dd', 'tv', 'net10', 'net20'))
        assert mx < 1e-12, (U, WIN, mx)
        say('核对：相位 0 的 80 个单模型 年化/夏普/回撤/换手/净10/净20 与 %s 一致（最大差 %.1e）' % (
            'w611/robust_metrics.csv' if WIN == 611 else 'robust_metrics.csv', mx))

        # ---------- 一、相位敏感性 ----------
        say('\n--- 一、起点（相位）敏感性（每 5 日一期，前 30 只等权；16 种子均值）---')
        say('%-4s %-10s %4s %10s %10s %10s | %s' % ('相位', '首个调仓日', '期数', 'MASTER年化', 'MASTER净10', 'MASTER净20',
                                                  '  '.join('%s年化' % NAME[g] for g in GROUPS[1:])))
        for off in range(STEP):
            mean = lambda g, k: 100 * np.mean([M[(g, s, off)][k] for s in range(16)])
            say('%-6d %-12s %4d %9.2f%% %9.2f%% %9.2f%% | %s' % (
                off, dates[off], M[('base', 0, off)]['n'], mean('base', 'ann'), mean('base', 'net10'), mean('base', 'net20'),
                '  '.join('%8.2f%%' % mean(g, 'ann') for g in GROUPS[1:])))
        avg = lambda g, s, k: np.mean([M[(g, s, o)][k] for o in range(STEP)])
        say('%-6s %-12s %4s %9.2f%% %9.2f%% %9.2f%% | %s' % (
            '平均', '5 个相位', '', *[100 * np.mean([avg('base', s, k) for s in range(16)]) for k in ('ann', 'net10', 'net20')],
            '  '.join('%8.2f%%' % (100 * np.mean([avg(g, s, 'ann') for s in range(16)])) for g in GROUPS[1:])))
        say('MASTER 年化超额的相位间极差 %.2f pp；扣 20bp 后为负的相位：%s' % (
            100 * (max(np.mean([M[('base', s, o)]['ann'] for s in range(16)]) for o in range(STEP))
                   - min(np.mean([M[('base', s, o)]['ann'] for s in range(16)]) for o in range(STEP))),
            [o for o in range(STEP) if np.mean([M[('base', s, o)]['net20'] for s in range(16)]) < 0] or '无'))
        say('\n配对差（逐种子，n=16；pp；括号内为 为正种子数/16，单样本 t 检验 p）：')
        for A, B in PAIRS:
            for k, nm in (('ann', '年化超额'), ('net10', '净超额10bp'), ('net20', '净超额20bp')):
                cells = []
                for off in range(STEP):
                    m, npos, p = ptest([M[(A, s, off)][k] - M[(B, s, off)][k] for s in range(16)])
                    cells.append('相位%d %+5.2f (%2d/16, p=%.2g)' % (off, 100 * m, npos, p))
                m, npos, p = ptest([avg(A, s, k) - avg(B, s, k) for s in range(16)])
                cells.append('5相位平均 %+5.2f (%2d/16, p=%.2g)' % (100 * m, npos, p))
                say('  %-9s − %-8s %-9s ' % (NAME[A], NAME[B], nm) + ' | '.join(cells))
            say('')

        # ---------- 二、缺失收益替代 ----------
        if WIN == 611:
            pk = list(range(0, nd, STEP))
            assert len(pk) == 123, len(pk)
            say('--- 二、缺失收益替代敏感性（相位 0，%d 期 × 30 只）---' % len(pk))
            say('调仓日上标签缺失的股票占比平均 %.2f%%' % (100 * np.mean([np.isnan(labels[cut[i]:cut[i + 1]]).mean() for i in pk])))
            for g in GROUPS:
                nm_ = np.array([NM[(g, s)] for s in range(16)])
                say('  %-9s 每个种子选中标签缺失股票 平均 %.2f 次（%d–%d）| 年化超额：%s' % (
                    NAME[g], nm_.mean(), nm_.min(), nm_.max(),
                    '，'.join('%s %.2f%%' % (SUBNAME[k], 100 * np.mean([M[(g, s, 'sub')][k] for s in range(16)])) for k in SUBS)))
            say('配对差（逐种子，n=16；pp）：')
            for A, B in PAIRS:
                dm = np.array([NM[(A, s)] - NM[(B, s)] for s in range(16)])
                pm = stats.ttest_1samp(dm, 0).pvalue if dm.std() > 0 else 1.0
                cells = []
                for k in SUBS:
                    m, npos, p = ptest([M[(A, s, 'sub')][k] - M[(B, s, 'sub')][k] for s in range(16)])
                    cells.append('%s %+5.2f (%2d/16, p=%.2g)' % (SUBNAME[k], 100 * m, npos, p))
                say('  %-9s − %-8s 缺失次数差 %+.2f（p=%.2g）| 年化超额差：%s' % (NAME[A], NAME[B], dm.mean(), pm, ' | '.join(cells)))

pd.DataFrame(phase_rows).to_csv('r3_out/portfolio_phase.csv', index=False)
pd.DataFrame(miss_rows).to_csv('r3_out/portfolio_missing.csv', index=False)
say('\n逐种子逐相位指标写入 r3_out/portfolio_phase.csv（611 与 619），缺失收益替代写入 r3_out/portfolio_missing.csv（611）')
out.close()
