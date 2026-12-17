"""行业标签时点的敏感性检验：不重训，测试时换用冻结 / 滞后的行业分类给对齐真实图模型重新打分（2026-10-12，
回复意见第 8 条「带公告日期的行业分类数据」之后的敏感性检验；日期映射移植自 r3_ind_variants.py 的 V4，
模型构建移植自 build_preds.py / r3_swap_fixed.py）。
目的：对齐真实图模型（graph_gat_si，16 个种子，两池）在 611 天测试窗口上，测试时把每天的行业邻接矩阵换成
  V0      原样（当天生效的申万一级分类；必须复现 w611/backup_server/results_SI300|800 的 RankIC，容差 2e-6）；
  FREEZE  2021-07-29 之后的每一天都用 2021-07-29 当天生效的分类建图（当天还没有标签的股票保留自己当天的标签）；
  LAG30   每天 t 用 t − 30 个日历日当天生效的分类建图；
  LAG90   每天 t 用 t − 90 个日历日当天生效的分类建图
  （滞后日还没有标签的股票同样保留自己当天的标签；预检 内部复核记录 显示 611 天内两池这类股票日为 0，
  本脚本再计数一次）。
  每个变体报：RankIC 均值；相对 V0 的变化（按种子配对：均值、下降的种子数、t 检验 p）；对齐增益
  （变体 − MASTER，MASTER 取 preds/{U}_base_daily.csv 同样 611 天：均值、为正的种子数、t 检验 p）。
  另报切换后 346 天（2021-07-30 起，FREEZE 只在这段改图）的同样数字。
读法（必须随数字一起写）：这只是敏感性检验。行业历史是 2026-08-29 抓取的事后快照，记录带有晚于生效日的更新戳
  （台账 #60、#74），2021-07-29 的「旧分类」与各记录的计入日期本身也来自这份快照，所以冻结或滞后都不能给
  事后修订记录造成的前视定界；它只说明增益对「哪天的分类」这一选择是否敏感。
做法：测试集按天只读一遍，每天先由官方路径 IndustryGraph.adj_for 取 V0 的邻接矩阵（row_normalize=False、self_loop=False，
  与 graph_gat_si 的训练设置相同），再用 IndustryGraph.industry_of(股票, 参考日) + build_adj 建各变体的矩阵；某变体当天
  矩阵与 V0 逐元素相同时直接沿用 V0 的成绩（不再前向），否则 16 个模型各前向一次（model(feature.float(), adj)，
  与 SequenceModel.predict 相同）。
  交叉核对：每个变体另写成一份改过的行业历史（见 variant_graph），种子 3、11 经未改动的官方 SequenceModel.predict
  （MASTER_TEST_START=2020-07-01）重算 611 天 RankIC，与主循环相差须 < 2e-6。
输入：backup_server/model/{U}_opensource_graph_gat_si_{s}.pkl（s=0..15）；data/opensource/{U}_dl_test.pkl；industry_raw.csv；
  核对用 w611/backup_server/results_SI{300,800}/graph_gat_si_*.csv（611 天记录）、backup_server/ 下同名文件（619 天记录）、
  preds/{U}_graph_gat_si_daily.csv（逐日）；MASTER 用 preds/{U}_base_daily.csv，并与 w611/backup_server/results_{U}/base_*.csv 核对。
窗口：611 天（2020-07-01..2022-12-30；切换前 265 天，切换后 346 天）。打分照常覆盖 619 天（逐日独立），汇总只取 611 天；
  619 天只用于 V0 与服务器原记录的核对，不报结果。
输出：r3_out/ind_label_sensitivity_output.txt（每次运行重写）；r3_out/ind_label_sensitivity.csv（逐池、逐种子的 611 天与切换后
  RankIC、变化与增益）；r3_out/ind_label_sensitivity_{U}_daily.csv（逐变体、逐种子、逐日 IC / RankIC）；
  r3_out/ind_label_sensitivity_{U}_days.csv（逐日、逐变体的改图情况：是否改图、改标股票数、同行集合改变的股票数、回退股票数）。
用法：在 MASTER/ 下 PYTHONIOENCODING=utf-8 python r3_ind_label_sensitivity.py [csi300] [csi800]
  > r3_out/ind_label_sensitivity_stdout.log 2>&1（默认两池；需 GPU）。R3_REUSE_DAILY=1 时读回已有逐日结果只重做汇总。
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from base_model import calc_ic  # noqa: E402
from industry_graph import IndustryGraph  # noqa: E402
from master import MASTERModel  # noqa: E402

UNIS = sys.argv[1:] or ['csi300', 'csi800']
assert all(u in ('csi300', 'csi800') for u in UNIS), UNIS
T0, SWITCH, FREEZE = '2020-07-01', '2021-07-30', '2021-07-29'
LAGS = {'LAG30': 30, 'LAG90': 90}
VARS = ['V0', 'FREEZE', 'LAG30', 'LAG90']
CHECK_SEEDS = (3, 11)          # 官方 predict() 路径交叉核对的种子（与 r3_ind_variants.py 相同）
GKW = dict(row_normalize=False, self_loop=False)          # graph_gat_si 的训练设置（结果文件 row_normalize / self_loop 列均为 False）
OUTD = os.environ.get('R3_OUTD') or os.path.join(ROOT, 'r3_out')     # R3_OUTD 只在自测时用来改写输出目录
os.makedirs(OUTD, exist_ok=True)
out = open(os.path.join(OUTD, 'ind_label_sensitivity_output.txt'), 'w', encoding='utf-8')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    out.write(s + '\n')
    out.flush()


def ref_labels(ig, insts, date, ds, cur):
    """各变体当天用的标签（与 V0 标签 cur 等长）；返回 {变体: (标签, 回退股票数)}。
    参考日没有标签的股票保留自己当天的标签（FREEZE 按任务规定；LAG 同规则，预检显示不触发）。"""
    res = {'V0': (cur, 0)}
    refs = {'FREEZE': pd.Timestamp(FREEZE) if ds > FREEZE else None}
    for nm, L in LAGS.items():
        refs[nm] = pd.Timestamp(date) - pd.Timedelta(days=L)
    for nm, ref in refs.items():
        if ref is None:
            res[nm] = (cur, 0)
            continue
        old = ig.industry_of(insts, ref)
        res[nm] = ([o if o is not None else c for o, c in zip(old, cur)],
                   sum(1 for o, c in zip(old, cur) if o is None and c is not None))
    return res


def build(ig, BETA, U, s):
    """与 r3_swap_fixed.py 相同的构建（graph_gat_si 的结构；eval 下初始化方式与图分支私有生成器不起作用）。"""
    m = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=BETA,
                    gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                    train_stop_loss_thred=0.95, save_path='model', save_prefix='x', industry_graph=ig,
                    graph_kwargs=GKW, use_graph=True, graph_mode='gat', gate_init=0.1)
    m.load_param(os.path.join('backup_server', 'model', '%s_opensource_graph_gat_si_%d.pkl' % (U, s)))
    m.model.eval()
    return m


def variant_graph(nm):
    """官方路径交叉核对用（2026-10-12）：把变体写成一份改过的行业历史（内存中的 CSV，不落盘），交给 IndustryGraph，
    再由未改动的 SequenceModel.predict（_adj_for_batch → adj_for）打分。
      FREEZE：删去计入日期晚于 2021-07-29 的记录，但 2021-07-29 当天还没有生效记录（含行业代码）的股票保留全部记录
              → 2021-07-29 之后 industry_of(t) 取冻结日的分类、无标签股票取自己当天的标签，之前各天不变；
      LAGn：  全部计入日期推后 n 个日历日 → industry_of(t) 取计入 + n ≤ t 的最后一条，即 t − n 日生效的分类
              （滞后日无标签的股票在这条路径上为孤立点；主循环对这类股票保留当天标签，两池 611 天计数均为 0，故两者相同）。"""
    import io
    from industry_graph import normalize_code
    df = pd.read_csv('industry_raw.csv', dtype=str, encoding='utf-8-sig')
    df.columns = [str(c).strip().lstrip('﻿') for c in df.columns]
    sd = pd.to_datetime(df['计入日期'], errors='coerce')
    if nm == 'FREEZE':
        fz = pd.Timestamp(FREEZE)
        code = df['股票代码'].map(normalize_code)
        has = set(code[(sd <= fz) & df['行业代码'].notna()])
        df = df[(sd <= fz) | sd.isna() | ~code.isin(has)]
    else:
        df['计入日期'] = (sd + pd.Timedelta(days=LAGS[nm])).dt.strftime('%Y-%m-%d %H:%M:%S')
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return IndustryGraph(buf, level=1, verbose=False)


def infer(U, BETA, t_start, dl):
    """测试集按天读一遍，返回逐变体、逐种子、逐日的 IC / RankIC，以及逐日改图情况。"""
    ig = IndustryGraph('industry_raw.csv', level=1, verbose=False)
    models = [build(ig, BETA, U, s) for s in range(16)]
    dev = models[0].device
    assert dev.type == 'cuda', '需要 GPU（本机 RTX 5060 Ti）'
    L = models[0]._init_data_loader(dl, shuffle=False, drop_last=False)
    sp = L.sampler
    rows, days = [], []
    for k, data in enumerate(L):
        data = torch.squeeze(data, dim=0)
        feature = data[:, :, 0:-1].to(dev)
        lab = data[:, -1, -1].detach().numpy()
        i = sp.batch_order[k]
        assert i == k
        insts, date = sp.day_insts[i], sp.day_dates[i]
        assert len(insts) == feature.shape[0]
        ds = str(date)[:10]
        A0 = ig.adj_for(insts, date, as_tensor=False, **GKW)            # 官方路径（与 _adj_for_batch 相同）
        ig._cache.clear()                                                # 只读一遍，不需要缓存
        cur = ig.industry_of(insts, date)
        assert np.array_equal(A0, ig.build_adj(cur, **GKW)), '%s %s：V0 标签建图与官方 adj_for 不同' % (U, ds)
        labs = ref_labels(ig, insts, date, ds, cur)
        A = {'V0': A0}
        meta = dict(day=k, date=ds, n=len(insts))
        for nm in VARS[1:]:
            lv, fb = labs[nm]
            Av = ig.build_adj(lv, **GKW)
            ch = not np.array_equal(Av, A0)
            meta.update({'%s_changed' % nm: int(ch), '%s_relab' % nm: sum(1 for a, b in zip(lv, cur) if a != b),
                         '%s_peer' % nm: int((Av != A0).any(axis=1).sum()), '%s_fallback' % nm: fb})
            if ch:
                A[nm] = Av
        days.append(meta)
        At = {nm: torch.from_numpy(a).to(dev) for nm, a in A.items()}
        with torch.no_grad():
            for s, m in enumerate(models):
                res = {}
                for nm in VARS:
                    if nm in At:
                        pred = m.model(feature.float(), At[nm]).detach().cpu().numpy()
                        res[nm] = calc_ic(pred, lab) + (0,)
                    else:
                        res[nm] = res['V0'][:2] + (1,)                   # 与 V0 同图：沿用 V0 的成绩
                    rows.append((nm, s, k, ds) + res[nm])
        if k % 100 == 0:
            print('  %s day %d/%d %s  %.0fs' % (U, k, len(sp.day_dates), ds, time.time() - t_start), flush=True)
    D = pd.DataFrame(rows, columns=['variant', 'seed', 'day', 'date', 'IC', 'RIC', 'same_as_v0'])
    M = pd.DataFrame(days)
    del models
    torch.cuda.empty_cache()
    return D, M


def pstat(d):
    d = np.asarray(d, dtype=float)
    try:
        wp = stats.wilcoxon(d).pvalue
    except ValueError:
        wp = float('nan')
    return d.mean(), d.std(ddof=1), int((d > 0).sum()), int((d < 0).sum()), stats.ttest_1samp(d, 0).pvalue, wp


say('r3_ind_label_sensitivity.py 运行于 %s；窗口 611 天（>= %s）；切换日 %s；FREEZE 冻结日 %s；LAG 滞后 30 / 90 个日历日' % (
    time.strftime('%Y-%m-%d %H:%M:%S'), T0, SWITCH, FREEZE))
say('读法：敏感性检验。行业历史是事后快照（更新戳晚于生效日，台账 #60 #74），冻结 / 滞后用的旧分类与计入日期也来自同一快照，'
    '不能给事后修订记录造成的前视定界。')
tab = []
for U in UNIS:
    t_start = time.time()
    BETA = {'csi300': 5, 'csi800': 2}[U]
    sfx = U[3:]
    DAILY = os.path.join(OUTD, 'ind_label_sensitivity_%s_daily.csv' % U)
    DAYS = os.path.join(OUTD, 'ind_label_sensitivity_%s_days.csv' % U)
    REUSED = os.environ.get('R3_REUSE_DAILY') == '1' and os.path.exists(DAILY) and os.path.exists(DAYS)
    if REUSED:
        # 只重做汇总（例如改了打印格式）时用：读回上次推理写下的逐日结果，不重新推理，也不做官方 predict() 核对
        D = pd.read_csv(DAILY, dtype={'date': str})
        M = pd.read_csv(DAYS, dtype={'date': str})
        say('（%s：R3_REUSE_DAILY=1，复用已有逐日结果 %s，未重新推理，也不做官方 predict() 核对）' % (U, DAILY))
    else:
        dl = pickle.load(open(os.path.join('data', 'opensource', '%s_dl_test.pkl' % U), 'rb'))
        D, M = infer(U, BETA, t_start, dl)
        D.to_csv(DAILY, index=False)
        M.to_csv(DAYS, index=False)

    dates = sorted(D.date.unique())
    assert len(dates) == 619 and dates[8] == T0, (len(dates), dates[:9])
    W = D[D.date >= T0]
    MW = M[M.date >= T0]
    assert W.date.nunique() == 611 and W.date.min() == T0 and len(MW) == 611 and MW.date.min() == T0
    POST = W[W.date >= SWITCH]
    assert POST.date.nunique() == 346 and W[W.date < SWITCH].date.nunique() == 265
    R611 = W.groupby(['variant', 'seed']).RIC.mean()
    RPOST = POST.groupby(['variant', 'seed']).RIC.mean()

    say('\n==================== %s（beta=%d） ====================' % (U, BETA))
    # ---- 核对：V0 与记录、逐日与预测库；MASTER 预测库与 w611 记录 ----
    r611 = np.array([float(pd.read_csv(os.path.join('w611', 'backup_server', 'results_SI' + sfx, 'graph_gat_si_%d.csv' % s)).RankIC.iloc[-1]) for s in range(16)])
    r619 = np.array([float(pd.read_csv(os.path.join('backup_server', 'results_SI' + sfx, 'graph_gat_si_%d.csv' % s)).RankIC.iloc[-1]) for s in range(16)])
    v0 = R611.loc['V0'].values
    e611 = np.abs(v0 - r611).max()
    e619 = np.abs(D[D.variant == 'V0'].groupby('seed').RIC.mean().values - r619).max()
    pdly = pd.read_csv(os.path.join('preds', '%s_graph_gat_si_daily.csv' % U), dtype={'date': str})
    j = D[D.variant == 'V0'][['seed', 'date', 'RIC']].merge(pdly[['seed', 'date', 'RIC']], on=['seed', 'date'], suffixes=('', '_p'))
    assert len(j) == 16 * 619
    say('核对 V0（graph_gat_si）：611 天 RankIC 与 w611 记录最大差 %.1e（容差 2e-6）；619 天与服务器原记录最大差 %.1e；'
        '逐日 RankIC 与 preds/%s_graph_gat_si_daily.csv 最大差 %.1e' % (e611, e619, U, (j.RIC - j.RIC_p).abs().max()))
    assert e611 < 2e-6, '%s V0 611 天 RankIC 与记录不符（%.2e）' % (U, e611)
    assert e619 < 2e-4, '%s V0 619 天 RankIC 与原记录不符（%.2e）' % (U, e619)
    bd = pd.read_csv(os.path.join('preds', '%s_base_daily.csv' % U), dtype={'date': str})
    bW = bd[bd.date >= T0]
    assert bW.date.nunique() == 611 and bW.date.min() == T0 and len(bW) == 16 * 611
    assert set(bW.date) == set(W.date)
    base611 = bW.groupby('seed').RIC.mean().reindex(range(16)).values
    basePOST = bW[bW.date >= SWITCH].groupby('seed').RIC.mean().reindex(range(16)).values
    rb = np.array([float(pd.read_csv(os.path.join('w611', 'backup_server', 'results_' + U, 'base_%d.csv' % s)).RankIC.iloc[-1]) for s in range(16)])
    eb = np.abs(base611 - rb).max()
    say('核对 MASTER（preds/%s_base_daily.csv）：611 天 RankIC 与 w611/backup_server/results_%s/base_*.csv 最大差 %.1e（容差 2e-6）' % (U, U, eb))
    assert eb < 2e-6, '%s MASTER 611 天 RankIC 与记录不符（%.2e）' % (U, eb)
    say('核对：每天 V0 标签建图与官方 IndustryGraph.adj_for 逐元素相同（619 天全部断言通过%s）' % (
        '；本次复用逐日结果，断言见推理那次运行' if REUSED else ''))
    # ---- 官方 predict() 路径交叉核对：变体写成改过的行业历史，种子 3、11，611 天（MASTER_TEST_START=2020-07-01） ----
    if not REUSED:
        os.environ['MASTER_TEST_START'] = T0
        for nm in VARS[1:]:
            igv = variant_graph(nm)
            for s in CHECK_SEEDS:
                mm = build(igv, BETA, U, s)
                _, met = mm.predict(dl)
                mine = W[(W.variant == nm) & (W.seed == s)].RIC.mean()
                say('官方 predict() 核对 %-6s 种子 %2d：改写行业历史后 SequenceModel.predict 返回 611 天 RankIC %.6f，'
                    '本脚本 %.6f（差 %.1e）' % (nm, s, met['RIC'], mine, abs(met['RIC'] - mine)))
                assert abs(met['RIC'] - mine) < 2e-6, '%s %s 种子 %d 官方路径不符' % (U, nm, s)
                del mm
                igv._cache.clear()
            del igv
        del os.environ['MASTER_TEST_START']
        del dl
        torch.cuda.empty_cache()

    # ---- 各变体改了多少图（611 天） ----
    nsd = int(MW.n.sum())
    say('各变体的改图范围（611 天，%d 个股票日）：' % nsd)
    for nm in VARS[1:]:
        ch = MW[MW['%s_changed' % nm] == 1]
        say('  %-6s 图与 V0 不同的天数 %3d/611（切换后 %3d/346）%s；改标股票日 %6d（%.2f%%）；同行集合改变的股票日 %6d（%.2f%%）；'
            '参考日无标签、保留当天标签的股票日 %d' % (
                nm, len(ch), int((ch.date >= SWITCH).sum()),
                '，%s..%s' % (ch.date.min(), ch.date.max()) if len(ch) else '',
                int(MW['%s_relab' % nm].sum()), 100 * MW['%s_relab' % nm].sum() / nsd,
                int(MW['%s_peer' % nm].sum()), 100 * MW['%s_peer' % nm].sum() / nsd, int(MW['%s_fallback' % nm].sum())))

    # ---- 主结果 ----
    for blk, R, B, nd in (('611 天（2020-07-01..2022-12-30，正式口径）', R611, base611, 611),
                          ('切换后 346 天（2021-07-30..2022-12-30；FREEZE 只在这段改图）', RPOST, basePOST, 346)):
        say('\n--- %s ---' % blk)
        say('MASTER（preds/%s_base）RankIC 均值 %.5f（SD %.5f）' % (U, B.mean(), B.std(ddof=1)))
        v0b = R.loc['V0'].values
        for nm in VARS:
            v = R.loc[nm].values
            g = pstat(v - B)
            line = '  %-6s RankIC 均值 %.5f（SD %.5f）' % (nm, v.mean(), v.std(ddof=1))
            if nm != 'V0':
                c = pstat(v - v0b)
                line += '｜ − V0：均值 %+.5f，SD %.5f，下降 %2d/16，上升 %2d/16，t p=%.2g，Wilcoxon p=%.2g' % (c[0], c[1], c[3], c[2], c[4], c[5])
            say(line)
            say('  %-6s 对齐增益（− MASTER，同种子配对）：均值 %+.5f，SD %.5f，>0 %2d/16，t p=%.2g，Wilcoxon p=%.2g' % (
                nm, g[0], g[1], g[2], g[4], g[5]))
    for s in range(16):
        r = dict(universe=U, seed=s, rec611_graph_gat_si=r611[s], base_611=base611[s], base_post=basePOST[s])
        for nm in VARS:
            r['%s_611' % nm] = R611.loc[(nm, s)]
            r['%s_post' % nm] = RPOST.loc[(nm, s)]
            r['%s_minus_V0_611' % nm] = R611.loc[(nm, s)] - R611.loc[('V0', s)]
            r['%s_gain_611' % nm] = R611.loc[(nm, s)] - base611[s]
            r['%s_gain_post' % nm] = RPOST.loc[(nm, s)] - basePOST[s]
        tab.append(r)
    say('（%s 用时 %.0f 秒）' % (U, time.time() - t_start))

CSV = os.path.join(OUTD, 'ind_label_sensitivity.csv')
if len(UNIS) == 2:
    pd.DataFrame(tab).to_csv(CSV, index=False)
else:
    say('（只跑了 %s，未重写 %s）' % (UNIS, CSV))
out.close()
