"""analyze_backbone：换主干检验对齐构造的分析（2026-10-12，意见第 5 项）。
目的：在 GRU-221、Transformer-221（选项 GRU-158）上，比较纯容量分支「不对齐」与「对齐」两种做法相对已有基线的配对差值：
  每个主干、每个股票池给出两种做法的平均效应、配对差值 SD、同种子相关 r（Pearson，Fisher 95% 区间；Spearman）、
  正数种子数、配对 t / Wilcoxon p、检出 +0.002 所需种子数（与 r3_designs.py 相同的精确非中心 t：配对 t、双侧 α=0.05、功效 0.8；
  另给 SD 的 df=15 卡方区间下的种子数），以及两种做法差值方差之比（种子自助 95% 区间；Pitman–Morgan 相关方差相等检验）。
  另核对两臂各自的分布是否一致（对齐 − 不对齐 的均值与 p，两臂与基线的 SD），并列出 MASTER 上的同一比较（r3_out/designs.csv）作对照。
  设计说明：GRU 的 dropout 为 0，不对齐只经输出层初值失去耦合；Transformer 的 dropout 为 0.1，初值与 dropout 两条途径都在（见 run_backbone.py）。
  2026-10-13 补充（补实验分析计划.md 第 3 节，结果出来之前写定）：配对差值 SD 加卡方 95% 区间（df = n − 1；原来只给区间两端下的
  种子数）；差值方差之比加 Pitman–Morgan 反解的 95% 区间（主区间，与 Pitman–Morgan 检验一致：不含 1 ⇔ p<0.05；种子自助区间作核对）；
  预先指定的 4 个块（gru221 / transformer221 × CSI300 / CSI800，基线 = 本机推理主值）的 Pitman–Morgan p 做 Holm 校正，
  末尾列一张汇总表（gru158 等其他主干不进这个族）。
输入：
  基线（611 天，主值）：w611/backup_server/results_{U}/{bb}_{s}.csv 的 RankIC（本机推理统一预测库，build_w611.py），
        逐种子与 preds/{U}_{bb}_daily.csv 在 2020-07-01 起的 611 天均值核对（不符即停止）；
  基线（611 天，服务器推理，敏感性）：backup_server/daily_ic/{U}_{bb}.csv（619 行/种子），619 天均值与服务器记录核对；
  新臂：{root}/results_BB300|results_BB800/{bb}_ffn_{s}.csv、{bb}_ffn_si_{s}.csv 的 RankIC_611（run_backbone.py 在服务器上
        同一次预测算出），逐种子与 {root}/results_BB*/daily/{tag}_{s}.csv 的 611 天均值核对，并核对协议列。root 默认 backup_server。
窗口：611 天（2020-07-01..2022-12-30）。末尾单列 619 天对照块（新臂与基线都用服务器记录），只供核对，不与 611 天数字混用。
输出：r3_out/backbone_output.txt、r3_out/backbone.csv（611 天，逐股票池、主干、设计）、r3_out/backbone_summary.csv（2026-10-13 新增：
      汇总表，含 Holm 校正后的 p）。
用法：在 MASTER/ 下 python analyze_backbone.py [--root backup_server] [--backbones gru221,transformer221] [--partial]
      （仅 CPU）。缺种子时默认跳过该块并以退出码 2 结束；--partial 时用已有种子分析并在标题注明「未完成」。
      复现标记缺失或不符、代码 md5 不一、GPU 不是 RTX 5090 时，正式分析以退出码 3 结束（2026-10-12）。"""
import argparse, json, math, os, sys
import numpy as np, pandas as pd
from scipy import stats

START, NDAY, NS = '2020-07-01', 611, 16
SEEDS = list(range(NS))
DELTA = 0.002
OUTD = {'csi300': 'results_BB300', 'csi800': 'results_BB800'}
BB = {'gru221': ('gru', 221), 'transformer221': ('transformer', 221), 'gru158': ('gru', 158)}
GEN_OFFSET = 7919

ap = argparse.ArgumentParser()
ap.add_argument('--root', default='backup_server', help='新臂结果所在目录（其下有 results_BB300 / results_BB800）')
ap.add_argument('--backbones', default='gru221,transformer221')
ap.add_argument('--partial', action='store_true')
ap.add_argument('--out', default='r3_out/backbone_output.txt')
ap.add_argument('--csv', default='r3_out/backbone.csv')
ap.add_argument('--base-root', default='.', help='基线输入所在的 MASTER 目录（w611/、preds/、backup_server/ 的上级）')
a = ap.parse_args()
BBS = [b.strip() for b in a.backbones.split(',') if b.strip()]
assert all(b in BB for b in BBS), BBS
os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
sys.stdout.reconfigure(encoding='utf-8')
out = open(a.out, 'w', encoding='utf-8')
RT = dict(float_precision='round_trip')


def say(*x):
    s = ' '.join(str(v) for v in x); print(s, flush=True); out.write(s + '\n'); out.flush()


# ---------------------------------------------------------------- 种子数（与 r3_designs.py 第 72–98 行同一算法，逐字照抄）
NAN_FIX = []


def _pow2(tc, df, nc):
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)
    assert not np.isnan(up), ('nct 右尾 nan', tc, df, nc)
    if np.isnan(lo):
        lo = stats.nct.sf(tc, df, -nc)
        assert nc > 3 and 0 <= lo <= stats.norm.cdf(-nc) * (1 + 1e-9), ('nct 左尾 nan 且替代值不可信', tc, df, nc, lo)
        NAN_FIX.append((df, nc, lo))
    return up + lo


def n_exact(sd, dd, two_sample=False):
    prev = 0.0
    for n in range(3, 5000):
        df = 2 * n - 2 if two_sample else n - 1
        tc, nc = stats.t.ppf(.975, df), dd / (sd / math.sqrt(n))
        p = _pow2(tc, df, nc)
        assert p >= prev - 1e-12, ('功效随 n 下降', sd, dd, n, prev, p)
        if p >= .8:
            return n
        prev = p
    return 5000


def fmt_n(n):
    return '-' if n is None else ('>=5000' if n >= 5000 else str(int(n)))


LO_F = math.sqrt(15 / stats.chi2.ppf(.975, 15))
HI_F = math.sqrt(15 / stats.chi2.ppf(.025, 15))

# 算法自检：对 r3_designs.py 的输出（若在）复算 +0.002 所需种子数，必须相同
_dz = os.path.join(a.base_root, 'r3_out', 'designs.csv')
MASTER_REF = None
if os.path.exists(_dz):
    MASTER_REF = pd.read_csv(_dz)
    MASTER_REF = MASTER_REF[MASTER_REF.window == 611]
    for _, x in MASTER_REF.iterrows():
        assert n_exact(x.sd_diff, DELTA) == int(x['n_0.002']), ('n_exact 与 r3_designs 不一致', x.design)


# ---------------------------------------------------------------- 读数
def base_611(U, bb):
    """已有基线 16 个种子的 611 天 RankIC：w611 镜像（主值），与 preds 逐日均值核对。"""
    v = np.array([float(pd.read_csv('%s/w611/backup_server/results_%s/%s_%d.csv' % (a.base_root, U, bb, s), **RT).RankIC.iloc[0])
                  for s in SEEDS])
    d = pd.read_csv('%s/preds/%s_%s_daily.csv' % (a.base_root, U, bb), **RT)
    d = d[d.date >= START]
    g = d.groupby('seed')
    assert sorted(g.groups) == SEEDS and g.size().eq(NDAY).all() and g.date.min().eq(START).all(), (U, bb)
    mx = float(np.abs(g.RIC.mean().values - v).max())
    assert mx < 1e-12, (U, bb, mx)
    return v


def base_server(U, bb):
    """服务器推理的逐日 IC（backup_server/daily_ic，619 天）：619 天均值与服务器结果记录核对，返回 611 / 619 天均值。"""
    d = pd.read_csv('%s/backup_server/daily_ic/%s_%s.csv' % (a.base_root, U, bb), **RT)
    g = d.groupby('seed')
    assert sorted(g.groups) == SEEDS and g.size().eq(619).all(), (U, bb)
    rec = np.array([float(pd.read_csv('%s/backup_server/results_%s/%s_%d.csv' % (a.base_root, U, bb, s), **RT).RankIC.iloc[0])
                    for s in SEEDS])
    m619 = np.array([np.mean(list(g.get_group(s).sort_values('day').RIC)) for s in SEEDS])
    assert np.abs(m619 - rec).max() < 1e-12, (U, bb, np.abs(m619 - rec).max())
    d6 = d[d.date >= START]
    g6 = d6.groupby('seed')
    assert g6.size().eq(NDAY).all() and g6.date.min().eq(START).all()
    return np.array([np.mean(list(g6.get_group(s).sort_values('day').RIC)) for s in SEEDS]), rec


def arm(U, bb, which):
    """新臂（run_backbone.py 输出）：返回 {seed: (RankIC_611, RankIC_619, 行)}，逐项核对协议与逐日文件。"""
    arch, d_feat = BB[bb]
    tag = bb + ('_ffn_si' if which == 'ffn_si' else '_ffn')
    res = {}
    for s in SEEDS:
        fp = '%s/%s/%s_%d.csv' % (a.root, OUTD[U], tag, s)
        if not os.path.exists(fp):
            continue
        r = pd.read_csv(fp, dtype=str, keep_default_na=False).iloc[0]
        ok = (r.universe == U and r.tag == tag and int(r.seed) == s and r.backbone == bb and r.arch == arch
              and int(r.d_feat) == d_feat and int(r.n_epoch) == 25 and int(r.stopped_at_epoch) == 24 and float(r.lr) == 1e-5
              and r.arm == which and r.extra_ffn == 'True' and r.shared_init == str(which == 'ffn_si')
              and r.frozen_gate == 'False' and float(r.gate_init) == 0.1 and float(r.ffn_dropout) == 0.5
              and r.branch_gen_seed == (str(s + GEN_OFFSET) if which == 'ffn_si' else '')
              and r.train_days == '0' and r.n_days == '619' and r.n_days_611 == str(NDAY) and r.first_day_611 == START)
        assert ok, ('协议列不符', fp, dict(r))
        dd = pd.read_csv('%s/%s/daily/%s_%d.csv' % (a.root, OUTD[U], tag, s), **RT).sort_values('day')
        assert len(dd) == 619 and (dd.seed == s).all()
        d6 = dd[dd.date >= START]
        assert len(d6) == NDAY and d6.date.iloc[0] == START
        v611, v619 = float(r.RankIC_611), float(r.RankIC)
        assert abs(np.mean(list(d6.RIC)) - v611) < 1e-12 and abs(np.mean(list(dd.RIC)) - v619) < 1e-12, fp
        res[s] = (v611, v619, r)
    return res


def coupling(x, b):
    r, p = stats.pearsonr(x, b); rs, _ = stats.spearmanr(x, b)
    n = len(x); z = np.arctanh(r); se = 1 / math.sqrt(n - 3)
    return r, p, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se), rs


def design_row(U, bb, key, label, x, b, n_avail):
    d = x - b
    m, sd = d.mean(), d.std(ddof=1)
    n = len(d)
    t = stats.ttest_1samp(d, 0)
    w = stats.wilcoxon(d) if n >= 6 else None
    ci = stats.t.interval(0.95, n - 1, loc=m, scale=sd / math.sqrt(n))
    r, pr, rlo, rhi, rs = coupling(x, b)
    # 2026-10-13：配对差值 SD 的卡方 95% 区间（df = n − 1，主估计量之一）
    sd_lo, sd_hi = sd * math.sqrt((n - 1) / stats.chi2.ppf(.975, n - 1)), sd * math.sqrt((n - 1) / stats.chi2.ppf(.025, n - 1))
    return dict(universe=U, window=611, backbone=bb, design=key, label=label, n_seeds=n, mean=m, sd_diff=sd, sd_lo=sd_lo, sd_hi=sd_hi,
                r_arms=r, p_r=pr, r_lo=rlo, r_hi=rhi, rho=rs, pos=int((d > 0).sum()), p_t=t.pvalue,
                p_wilcoxon=np.nan if w is None else w.pvalue, ci_lo=ci[0], ci_hi=ci[1],
                n_002=n_exact(sd, DELTA), n_002_chi2_lo=n_exact(sd * LO_F, DELTA), n_002_chi2_hi=n_exact(sd * HI_F, DELTA),
                n_obs=n_exact(sd, abs(m)) if abs(m) > 1e-6 else None, sd_arm=x.std(ddof=1), sd_base=b.std(ddof=1),
                sd_indep=math.sqrt(x.var(ddof=1) + b.var(ddof=1)), complete=n_avail == NS)


def show(R):
    # 2026-10-13：差值 SD 后加卡方 95% 区间列
    say('  %-28s %4s %9s %8s %18s %6s %15s %7s %5s %9s %9s %18s | %6s %13s %7s' % (
        '设计', '种子', '均值', '差值SD', 'SD 卡方95%', 'r', 'r 95%CI', 'Spear', '正数', 't p', 'Wilc p', '95% CI', 'n+.002', '卡方区间', 'n(实测)'))
    for x in R:
        say('  %-28s %4d %+9.5f %8.5f [%.5f, %.5f] %+6.2f [%+.2f, %+.2f] %+7.2f %2d/%-2d %9.2g %9.2g [%+.5f, %+.5f] | %6s [%4s, %5s] %7s' % (
            x['label'], x['n_seeds'], x['mean'], x['sd_diff'], x['sd_lo'], x['sd_hi'], x['r_arms'], x['r_lo'], x['r_hi'], x['rho'],
            x['pos'], x['n_seeds'], x['p_t'], x['p_wilcoxon'], x['ci_lo'], x['ci_hi'], fmt_n(x['n_002']), fmt_n(x['n_002_chi2_lo']),
            fmt_n(x['n_002_chi2_hi']), fmt_n(x['n_obs'])))


def var_ratio(du, da, rng):
    """var(d_u)/var(d_a)：点估计、种子自助 95% 区间、Pitman–Morgan 检验（两相关变量方差相等 ⇔ corr(d_u+d_a, d_u−d_a)=0）。"""
    n = len(du)
    vr = du.var(ddof=1) / da.var(ddof=1)
    bs = []
    for _ in range(5000):
        i = rng.integers(0, n, n)
        if da[i].var(ddof=1) > 0:
            bs.append(du[i].var(ddof=1) / da[i].var(ddof=1))
    bs = np.array(bs)
    rpm = np.corrcoef(du + da, du - da)[0, 1]
    tpm = rpm * math.sqrt((n - 2) / (1 - rpm ** 2))
    ppm = 2 * stats.t.sf(abs(tpm), n - 2)
    # 2026-10-13：由 Pitman–Morgan 检验反解的 95% 区间（主区间；不含 1 ⇔ ppm<0.05）：
    # 比值 × [K−√(K²−1), K+√(K²−1)]，K = 1 + 2(1−r²)t²/(n−2)，r = corr(d_u, d_a)，t 为 df=n−2 的 0.975 分位
    r = np.corrcoef(du, da)[0, 1]
    K = 1 + 2 * (1 - r ** 2) * stats.t.ppf(.975, n - 2) ** 2 / (n - 2)
    q = math.sqrt(K * K - 1)
    return vr, np.quantile(bs, .025), np.quantile(bs, .975), ppm, vr * (K - q), vr * (K + q)


# ---------------------------------------------------------------- 主体
say('analyze_backbone（2026-10-12）：换主干检验对齐构造。窗口 611 天（%s 起），种子 0–15；新臂目录 %s；主干 %s' % (START, a.root, BBS))
say('所需种子数：精确非中心 t，配对 t，双侧 α=0.05，功效 0.8（与 r3_designs.py 同一算法%s）；卡方区间 = SD × [%.3f, %.3f]（df=15 的 95%%）' % (
    '，已对 r3_out/designs.csv 逐行复算核对' if MASTER_REF is not None else '', LO_F, HI_F))
rng = np.random.default_rng(20261012)
ALL, MISSING, B619 = [], [], []
# 2026-10-13：预先指定的 Holm 族（补实验分析计划.md）：gru221、transformer221 两个主干 × 两个股票池，基线 = 本机推理主值
FAMILY, SUMMARY = ('gru221', 'transformer221'), []
AUDIT = []   # 2026-10-12：复现标记、代码 md5、GPU 任一不符都记下；正式分析（非 --partial）据此以非零退出码结束
for U in ('csi300', 'csi800'):
    say('\n==================== %s（611 天）====================' % U.upper())
    for bb in BBS:
        A = {w: arm(U, bb, w) for w in ('ffn', 'ffn_si')}
        have = sorted(set(A['ffn']) & set(A['ffn_si']))
        miss = {w: [s for s in SEEDS if s not in A[w]] for w in A}
        if any(miss.values()):
            MISSING.append((U, bb, miss))
            say('--- %s：未完成（缺 不对齐 %s；缺 对齐 %s）' % (bb, miss['ffn'] or '无', miss['ffn_si'] or '无'))
            if not a.partial or len(have) < 4:
                continue
        b = base_611(U, bb)
        bs611, bs619 = base_server(U, bb)
        idx = np.array(have)
        xb = b[idx]
        xu = np.array([A['ffn'][s][0] for s in have]); xa = np.array([A['ffn_si'][s][0] for s in have])
        done = len(have) == NS
        md5 = sorted({A[w][s][2].code_md5 for w in A for s in have}); gpus = sorted({A[w][s][2].gpu for w in A for s in have})
        say('--- %s %s：基线 = 已有 %s（16 个种子，本机推理 611 天）；新臂 %d 个种子%s；代码 md5 %s；GPU %s' % (
            U, bb, bb, len(have), '' if done else '（未完成）', md5, gpus))
        if len(md5) != 1 or any('5090' not in g for g in gpus):
            say('  ** 注意：新臂不是同一份代码或不全在 RTX 5090 上训练，配对的逐位前提不成立 **')
            AUDIT.append('%s %s md5/GPU' % (U, bb))
        # 服务器第一步的复现检验与预检标记（run_backbone.py check / preflight）：必须通过、覆盖本主干、代码 md5 与新臂相同
        for sub in ('_check', '_pre'):
            fp = os.path.join(a.root, OUTD[U], sub, 'PASS.json')
            if not os.path.exists(fp):
                say('  ** 注意：缺 %s（复现检验 / 预检记录未带回）**' % fp)
                AUDIT.append('%s %s 缺 %s' % (U, bb, sub))
                continue
            z = json.load(open(fp, encoding='utf-8'))
            ok = bool(z['passed']) and bb in list(z['backbones']) and [z['code_md5']] == md5 and int(z.get('train_days', 0)) == 0
            say('  %s %s：passed=%s，主干 %s，md5 %s，GPU %s %s' % (sub, fp, z['passed'], list(z['backbones']), z['code_md5'],
                z['gpu'], '一致' if ok else '** 与新臂不一致 **'))
            if not ok:
                AUDIT.append('%s %s %s 不一致' % (U, bb, sub))
            if sub == '_check':
                d0 = z['details'][bb] if bb in z['details'] else None
                if d0 is not None:
                    say('    复现：seed 0 RankIC 重算 %r / 记录 %r，逐位相等 %s；权重 %s' % (
                        d0['got']['RankIC'], d0['ref']['RankIC'], d0['equal']['RankIC'], d0['weights']))
        say('  均值（SD）：基线 %.5f（%.5f）  不对齐 %.5f（%.5f）  对齐 %.5f（%.5f）' % (
            xb.mean(), xb.std(ddof=1), xu.mean(), xu.std(ddof=1), xa.mean(), xa.std(ddof=1)))
        R = [design_row(U, bb, 'unaligned', '不对齐 _ffn − 基线', xu, xb, len(have)),
             design_row(U, bb, 'aligned', '对齐 _ffn_si − 基线', xa, xb, len(have))]
        show(R)
        du, da = xu - xb, xa - xb
        vr, lo, hi, ppm, pmlo, pmhi = var_ratio(du, da, rng)
        say('  差值方差之比 不对齐/对齐 = %.1f（SD 之比 %.2f；Pitman–Morgan 95%% [%.1f, %.1f]，方差相等 p=%.2g；种子自助 95%% [%.1f, %.1f]）' % (
            vr, math.sqrt(vr), pmlo, pmhi, ppm, lo, hi))
        say('  独立随机流（两臂方差相加）SD：不对齐 %.5f，对齐 %.5f → +0.002 需 %s / %s 个种子（配对算法）' % (
            R[0]['sd_indep'], R[1]['sd_indep'], fmt_n(n_exact(R[0]['sd_indep'], DELTA)), fmt_n(n_exact(R[1]['sd_indep'], DELTA))))
        dd = xa - xu
        tt = stats.ttest_1samp(dd, 0)
        say('  两臂各自的分布：对齐 − 不对齐 均值 %+.5f（SD %.5f，t p=%.2g，>0 %d/%d）；SD 不对齐 %.5f / 对齐 %.5f / 基线 %.5f' % (
            dd.mean(), dd.std(ddof=1), tt.pvalue, int((dd > 0).sum()), len(dd), xu.std(ddof=1), xa.std(ddof=1), xb.std(ddof=1)))
        # 敏感性：基线改用服务器推理的 611 天值（与新臂同一类硬件上的推理）
        xs = bs611[idx]
        Rs = [design_row(U, bb, 'unaligned_srv', '不对齐（基线=服务器推理）', xu, xs, len(have)),
              design_row(U, bb, 'aligned_srv', '对齐（基线=服务器推理）', xa, xs, len(have))]
        say('  敏感性（基线 611 天值改用服务器推理 daily_ic，与主值最大差 %.1e）：' % np.abs(xs - xb).max())
        show(Rs)
        for x in R + Rs:
            x.update(var_ratio_u_over_a=vr, var_ratio_lo=lo, var_ratio_hi=hi, p_pitman_morgan=ppm,
                     var_ratio_pm_lo=pmlo, var_ratio_pm_hi=pmhi,   # 2026-10-13
                     arms_diff_mean=dd.mean(), arms_diff_p=tt.pvalue)
        ALL += R + Rs
        if bb in FAMILY:   # 2026-10-13：Holm 族与末尾汇总表
            SUMMARY.append(dict(universe=U, backbone=bb, n=len(have), complete=done, sd_u=R[0]['sd_diff'], sd_u_lo=R[0]['sd_lo'],
                                sd_u_hi=R[0]['sd_hi'], sd_a=R[1]['sd_diff'], sd_a_lo=R[1]['sd_lo'], sd_a_hi=R[1]['sd_hi'],
                                r_u=R[0]['r_arms'], r_a=R[1]['r_arms'], vr=vr, pm_lo=pmlo, pm_hi=pmhi, p_pm=ppm, bs_lo=lo, bs_hi=hi))
        B619.append((U, bb, have, bs619[idx], np.array([A['ffn'][s][1] for s in have]), np.array([A['ffn_si'][s][1] for s in have])))
    if MASTER_REF is not None:
        say('  对照：MASTER 上的同一比较（r3_out/designs.csv，611 天）')
        for k, nm in (('cap_unaligned', '不对齐 base_ffn − base'), ('cap_aligned', '对齐 base_ffn_si − base')):
            x = MASTER_REF[(MASTER_REF.universe == U) & (MASTER_REF.design == k)].iloc[0]
            say('    %-26s 均值 %+.5f  差值SD %.5f  r %+.2f  正数 %d/16  +0.002 需 %s 个种子' % (
                nm, x['mean'], x.sd_diff, x.r_arms, int(x.pos), fmt_n(int(x['n_0.002']))))

if ALL:
    pd.DataFrame(ALL).to_csv(a.csv, index=False)

# 2026-10-13：汇总表与 Holm（族 = 有结果的 gru221 / transformer221 块；族不满 4 块或有未完成块时在标题注明，不作正式结论）
if SUMMARY:
    ps = np.array([x['p_pm'] for x in SUMMARY])
    order, run, adj = np.argsort(ps), 0.0, np.empty(len(ps))
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    full_family = len(SUMMARY) == 2 * len(FAMILY) and all(x['complete'] for x in SUMMARY)
    say('\n==================== 汇总（611 天；主估计量）%s ====================' % (
        '' if full_family else '（族不完整或有未完成块：%d 块，仅供检查，不作正式结论）' % len(SUMMARY)))
    say('  %-7s %-15s %3s  %-27s %-27s %-13s %-30s %-9s %-9s %s' % ('股票池', '主干', 'n', '不对齐 差值SD [卡方95%]', '对齐 差值SD [卡方95%]',
                                                               'r 不对齐/对齐', '方差比 不对齐/对齐 [PM 95%]', 'PM p', 'Holm p', '自助 95%'))
    for x, h in zip(SUMMARY, adj):
        x['p_holm'] = h
        say('  %-7s %-15s %3d  %.5f [%.5f, %.5f]  %.5f [%.5f, %.5f]  %+.2f / %+.2f  %8.1f [%.1f, %.1f]  %9.2g %9.2g [%.1f, %.1f]' % (
            x['universe'], x['backbone'], x['n'], x['sd_u'], x['sd_u_lo'], x['sd_u_hi'], x['sd_a'], x['sd_a_lo'], x['sd_a_hi'],
            x['r_u'], x['r_a'], x['vr'], x['pm_lo'], x['pm_hi'], x['p_pm'], h, x['bs_lo'], x['bs_hi']))
    sfp = os.path.splitext(a.csv)[0] + '_summary.csv'
    pd.DataFrame(SUMMARY).to_csv(sfp, index=False)
    say('  汇总写入 %s' % sfp)

say('\n==================== 619 天对照（新臂与基线都用服务器记录；仅供核对，不与上面的 611 天数字混用）====================')
for U, bb, have, b9, u9, a9 in B619:
    for nm, x in (('不对齐', u9), ('对齐', a9)):
        d = x - b9
        say('  %s %-15s %-4s 均值 %+.5f  差值SD %.5f  r %+.2f  正数 %d/%d  +0.002 需 %s 个种子' % (
            U, bb, nm, d.mean(), d.std(ddof=1), np.corrcoef(x, b9)[0, 1], int((d > 0).sum()), len(d), fmt_n(n_exact(d.std(ddof=1), DELTA))))
say('\nnct 左尾 nan、改用 nct.sf 的次数：%d' % len(NAN_FIX))
if MISSING:
    say('未完成的块：%s' % ['%s %s' % (u, b) for u, b, _ in MISSING])
if AUDIT:
    say('审计未通过：%s' % AUDIT)
say('输出：%s%s' % (a.out, '、' + a.csv if ALL else '（无完整块，未写 csv）'))
out.close()
sys.exit(2 if MISSING and not a.partial else 3 if AUDIT and not a.partial else 0)
