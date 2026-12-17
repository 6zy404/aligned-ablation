"""拆分对齐分析（2026-10-12，实验 4）：完整对齐的两部分——初值对齐与随机数流对齐——各起多大作用。
四个行业图 GAT 臂（CSI300，统一协议 25 轮，申万一级真实图，门控初值 0.1），各与同种子原版 MASTER（base）配对：
  plain  graph_gat            不对齐（初值与掩码流都与 base 错开）      w611/backup_server/results_B/
  init   graph_gat_init_si    只对齐初值（掩码流与 plain 逐位相同）       --split-dir（run_split.py 的输出）
  stream graph_gat_stream_si  只对齐随机数流（初值与 plain 逐位相同）     --split-dir
  full   graph_gat_si         两者都对齐（论文的对齐设计）               w611/backup_server/results_SI300/
  base   原版 MASTER                                                   w611/backup_server/results_csi300/
种子 0–15（2026-10-13 改：新臂改跑 16 个种子，与已有臂相同，默认 --seeds 0-15；原为 0–7。服务器上 run_split.py 的默认仍是 0-7，
  正式运行须显式加 --seeds 0-15，见 补实验分析计划.md）。
窗口：611 天（2020-07-01..2022-12-30），口径与 build_w611.py 相同（RankIC = 611 天逐日 RankIC 均值）。
  已有臂读 611 天镜像 w611/（由 preds/ 本机推理逐日值重算），并与 preds/csi300_{tag}_daily.csv 按 611 天重算的值核对；
  新臂读 run_split.py 写的逐日文件 {tag}_{seed}_daily.csv（服务器上训练时直接记下的逐日值），按日期 >= 2020-07-01 截取
  611 天重算；先核对逐日文件 619 天均值与结果文件里的 RankIC 逐位相等、配置列与日志里的 align_mode 正确。
  （新臂的逐日值来自服务器，已有臂来自本机推理，两者对同一权重的差在 1e-6 量级，见 CONTEXT；远小于这里的效应。）
每个臂与 base 的配对比较（n = 种子数）：增益均值（臂 − base）、配对差 SD（ddof=1，附卡方 95% 区间）、
逐种子相关（Pearson，附 Fisher z 95% 区间）、增益为正的种子数、配对 t 检验 p 值；并给 SD 相对 plain 的比值与 2×2 表。
另给臂与臂之间的配对 SD 与相关（init 与 plain 共享掩码流、stream 与 plain 共享初值）、16 个种子的参照行
（已有臂 plain 与 full 的 16 个种子；种子为 0–15 时与主表逐位相同，脚本断言），以及 619 天口径的同一张表（单独一块，仅供核对）。
2026-10-13 补充（补实验分析计划.md 第 3、6 节，结果出来之前写定）：
  主估计量之二「差值方差之比」：var(d_x)/var(d_y)（d = 臂 − base），Pitman–Morgan 检验（两相关变量方差相等，t 分布 df=n−2）
  及由它反解的 95% 区间（主区间），种子自助 95% 百分位区间（5000 次，所有比值共用同一组重抽样，种子 20261013，作核对）；
  预先指定的 4 个比值（plain/init、plain/stream、init/full、stream/full）做 Holm 校正；plain/full 只作参照（#55 已报）。
  次要量：增益均值的 t 95% 区间；检出 +0.002 所需种子数（精确非中心 t，与 r3_designs.py / analyze_backbone.py 同一算法，
  并对 r3_out/designs.csv 逐行复算核对），及配对差 SD 取卡方区间两端时的种子数；log 比值的分解（仅描述，不检验）。
  分析前的门：新臂 16 个种子的结果、逐日、日志文件齐全（否则退出码 2）；{split-dir}/_check/PASS（run_split.py --check 的逐位
  复现检验）存在、passed 为真、轮数相同，其中的代码 md5 与 {split-dir}/CODE.json（正式任务所用代码）相同，日志里的 GPU / torch
  与检验时相同（否则退出码 1）。本机 MASTER/ 同名代码文件的 md5 只照录、不作门。
输入：--split-dir（默认 MASTER/results_SPLIT300，即服务器结果拷回本机的位置；不放 backup_server/，原因见 run_split.py）；--seeds（默认 0-15）；
      --expect-epochs（默认 25，本机冒烟测试时改）；--out（输出前缀，默认 r3_out/analyze_split）。
输出：{out}_output.txt（覆盖写）、{out}_csi300.csv（逐种子 611 天与 619 天 RankIC）与 {out}_stats.csv（611 天各配对与各比值的统计量，2026-10-13 新增）。
用法：python analyze_split.py"""
import argparse, hashlib, json, math, os, re, sys, time
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
U, START, END, N_ALL, N_WIN = 'csi300', '2020-07-01', '2022-12-30', 619, 611

ap = argparse.ArgumentParser()
ap.add_argument('--split-dir', default=os.path.join(HERE, 'results_SPLIT300'))
ap.add_argument('--seeds', default='0-15')   # 2026-10-13：0-7 → 0-15（新臂改跑 16 个种子，补实验分析计划.md）
ap.add_argument('--expect-epochs', type=int, default=25)
ap.add_argument('--out', default=os.path.join(HERE, 'r3_out', 'analyze_split'))
a = ap.parse_args()
if '-' in a.seeds:
    lo, hi = a.seeds.split('-'); SEEDS = list(range(int(lo), int(hi) + 1))
else:
    SEEDS = [int(x) for x in a.seeds.split(',') if x.strip()]
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
OUTF = open(a.out + '_output.txt', 'w', encoding='utf-8')


def say(*x):
    s = ' '.join(str(v) for v in x)
    print(s, flush=True); OUTF.write(s + '\n'); OUTF.flush()


W611 = os.path.join(HERE, 'w611', 'backup_server')
B619 = os.path.join(HERE, 'backup_server')
EXIST = {'base': ('results_csi300', 'base'), 'plain': ('results_B', 'graph_gat'), 'full': ('results_SI300', 'graph_gat_si')}
NEW = {'init': 'graph_gat_init_si', 'stream': 'graph_gat_stream_si'}
ORDER = ['base', 'plain', 'init', 'stream', 'full']
bad = []


def row(fp):
    d = pd.read_csv(fp, dtype=str, keep_default_na=False)
    assert len(d) == 1, fp
    return d.iloc[0]


def win_metrics(d):
    """d：一个种子的逐日表（619 行，列 date / IC / RIC）。返回 611 天的 IC、ICIR、RankIC、RankICIR（同 build_w611.metrics）。"""
    w = d[d.date >= START]
    assert len(w) == N_WIN and w.date.iloc[0] == START and w.date.iloc[-1] == END, (len(w), w.date.iloc[0], w.date.iloc[-1])
    ic, ric = w.IC.values, w.RIC.values
    return dict(IC=ic.mean(), ICIR=ic.mean() / ic.std(), RankIC=ric.mean(), RankICIR=ric.mean() / ric.std())


def check_cfg(r, tag, s, graph, epochs):
    """结果文件的配置列：股票池、轮数（跑满、不早停）、种子、图配置。"""
    ok = (r['tag'] == tag and int(r['seed']) == s and r['universe'] == U and int(r['n_epoch']) == epochs
          and int(r['stopped_at_epoch']) == epochs - 1)
    if graph:
        ok = ok and r['graph_mode'] == 'gat' and r['shuffle_seed'] == '' and r['graph_level'] == '1' \
            and r['row_normalize'] == 'False' and r['self_loop'] == 'False' and r['lam_trainable'] == 'True'
    if not ok:
        bad.append('%s seed %d 配置列不符' % (tag, s))


# ---------------------------------------------------------------- 读数据
V611 = {k: [] for k in ORDER}
V619 = {k: [] for k in ORDER}
say('===== 拆分对齐分析（%s，%s）=====' % (U, time.strftime('%Y-%m-%d %H:%M')))
say('种子 %s；窗口 611 天 %s..%s；新臂目录 %s；期望轮数 %d' % (SEEDS, START, END, a.split_dir, a.expect_epochs))

# ---------------------------------------------------------------- 分析前的门（2026-10-13，补实验分析计划.md 第 6 节）
# (1) 新臂结果齐全：缺任何种子的结果文件、逐日文件或日志即停（退出码 2）；计划规定 16 个种子，不用部分种子出数，也不中途增减种子。
miss = [os.path.join(a.split_dir, '%s_%d%s' % (tag, s, suf)) for tag in NEW.values() for s in SEEDS
        for suf in ('.csv', '_daily.csv', '.log') if not os.path.exists(os.path.join(a.split_dir, '%s_%d%s' % (tag, s, suf)))]
if miss:
    say('新臂结果不全（缺 %d 个文件），停止，不出数：%s%s' % (len(miss), miss[:6], ' …' if len(miss) > 6 else ''))
    sys.exit(2)
# (2) 逐位复现检验：run_split.py --check 写的 _check/PASS 必须在、passed 为真、轮数相同，其代码 md5 与正式任务的 CODE.json 相同；
#     各任务日志 [split] 行里的 GPU 与 torch 版本须与检验时相同（逐个种子在下面读日志时核对）。不符记入 bad，读完数据后以退出码 1 停止。
CODE_FILES = ('master.py', 'main.py', 'base_model.py', 'industry_graph.py')   # 同 run_split.py 的 CODE
PASSF, CODEF = os.path.join(a.split_dir, '_check', 'PASS'), os.path.join(a.split_dir, 'CODE.json')
PASS = None
if not os.path.exists(PASSF):
    bad.append('缺 %s（逐位复现检验没有通过或没有带回）' % PASSF)
elif not os.path.exists(CODEF):
    bad.append('缺 %s（正式任务所用代码的 md5 记录）' % CODEF)
else:
    with open(PASSF, encoding='utf-8') as f:
        PASS = json.load(f)
    with open(CODEF, encoding='utf-8') as f:
        CODE_RUN = json.load(f)
    if PASS.get('passed') is not True:
        bad.append('_check/PASS 的 passed 不为真')
    if PASS.get('epochs') != a.expect_epochs:
        bad.append('复现检验是 %s 轮，期望 %d 轮' % (PASS.get('epochs'), a.expect_epochs))
    if PASS.get('code') != CODE_RUN:
        bad.append('复现检验与正式任务的代码 md5 不同：检验 %s / 正式 %s' % (PASS.get('code'), CODE_RUN))
    loc = {f: hashlib.md5(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in CODE_FILES}
    say('逐位复现检验（%s）：passed=%s，%s 轮，GPU %s，torch %s；代码 md5 与正式任务 CODE.json %s；与本机 MASTER/ 同名文件 %s（仅照录）'
        % (PASS.get('time'), PASS.get('passed'), PASS.get('epochs'), PASS.get('gpu'), PASS.get('torch'),
           '相同' if PASS.get('code') == CODE_RUN else '**不同**', '相同' if PASS.get('code') == loc else '不同 %s' % loc))
    for ln in PASS.get('lines', []):
        say('  ' + ln)
pdaily = {}
for k, (d, tag) in EXIST.items():
    pdaily[k] = pd.read_csv(os.path.join(HERE, 'preds', '%s_%s_daily.csv' % (U, tag)))
    mx_mirror, mx_rec = 0.0, 0.0
    for s in SEEDS:
        r611, r619 = row(os.path.join(W611, d, '%s_%d.csv' % (tag, s))), row(os.path.join(B619, d, '%s_%d.csv' % (tag, s)))
        check_cfg(r611, tag, s, k != 'base', 25)
        ds = pdaily[k][pdaily[k].seed == s]
        assert len(ds) == N_ALL and ds.date.iloc[8] == START, (tag, s, len(ds))
        m = win_metrics(ds)
        mx_mirror = max(mx_mirror, abs(m['RankIC'] - float(r611['RankIC'])))
        mx_rec = max(mx_rec, abs(ds.RIC.mean() - float(r619['RankIC'])))
        assert float(r611['RankIC']) != float(r619['RankIC']), ('镜像与 619 天原记录相同，镜像不对', tag, s)
        V611[k].append(float(r611['RankIC'])); V619[k].append(float(r619['RankIC']))
    if mx_mirror > 1e-12:
        bad.append('%s：w611 镜像与 preds 逐日值按 611 天重算不一致（最大差 %.1e）' % (tag, mx_mirror))
    say('  %-6s %-14s w611 镜像 vs preds 611 天重算 最大差 %.1e；preds 619 天均值 vs 服务器原记录 最大差 %.1e'
        % (k, tag, mx_mirror, mx_rec))

for k, tag in NEW.items():
    mx_rec = 0.0
    for s in SEEDS:
        r = row(os.path.join(a.split_dir, '%s_%d.csv' % (tag, s)))
        check_cfg(r, tag, s, True, a.expect_epochs)
        log = open(os.path.join(a.split_dir, '%s_%d.log' % (tag, s)), encoding='utf-8', errors='replace').read()
        if not ('=== align_mode=%s ===' % k in log and 'align_mode=%s:' % k in log and '[split] %s seed %d' % (tag, s) in log):
            bad.append('%s seed %d：日志里没有 align_mode=%s 的记录' % (tag, s, k))
        # 2026-10-13：日志 [split] 行记下的 torch 版本与 GPU 须与逐位复现检验时相同（正式任务与检验在同一环境）
        mm = re.search(r'\[split\] %s seed %d：.*\| torch ([^，\s]+)，GPU (.+?)，逐日写入' % (re.escape(tag), s), log)
        if PASS is not None and (mm is None or (mm.group(1), mm.group(2)) != (PASS.get('torch'), PASS.get('gpu'))):
            bad.append('%s seed %d：日志里的 torch / GPU %s 与复现检验时 %s 不同或缺失'
                       % (tag, s, mm.groups() if mm else None, (PASS.get('torch'), PASS.get('gpu'))))
        # round_trip：按 repr 写出的浮点数逐位读回（pandas 默认解析器末位可能差 1 ulp），才能与结果文件逐位比对
        ds = pd.read_csv(os.path.join(a.split_dir, '%s_%d_daily.csv' % (tag, s)), float_precision='round_trip')
        assert len(ds) == N_ALL and (ds.seed == s).all() and (ds.tag == tag).all(), (tag, s)
        assert ds.date.iloc[0] == '2020-06-17' and ds.date.iloc[8] == START and ds.date.iloc[-1] == END, (tag, s)
        assert (ds.day.values == np.arange(N_ALL)).all(), (tag, s)
        m619 = float(np.mean(list(ds.RIC.values)))
        if m619 != float(r['RankIC']):
            bad.append('%s seed %d：逐日 619 天均值 %r 与结果文件 RankIC %r 不等' % (tag, s, m619, float(r['RankIC'])))
        mx_rec = max(mx_rec, abs(m619 - float(r['RankIC'])))
        V611[k].append(float(win_metrics(ds)['RankIC'])); V619[k].append(float(r['RankIC']))
    say('  %-6s %-20s 逐日 619 天均值 vs 结果文件 RankIC 最大差 %.1e；配置列与日志已核对' % (k, tag, mx_rec))

say('核对：' + ('全部通过' if not bad else '**不符：%s**' % bad))
if bad:
    sys.exit(1)
V611 = {k: np.array(v) for k, v in V611.items()}
V619 = {k: np.array(v) for k, v in V619.items()}
n = len(SEEDS)


# ---------------------------------------------------------------- 统计
def sd_ci(s, n):
    lo, hi = stats.chi2.ppf([0.975, 0.025], n - 1)
    return s * np.sqrt((n - 1) / lo), s * np.sqrt((n - 1) / hi)


def r_ci(r, n):
    if n < 4 or abs(r) >= 1:
        return np.nan, np.nan
    z, se = np.arctanh(r), 1 / np.sqrt(n - 3)
    return np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


# 2026-10-13：检出 +0.002 所需种子数（次要量）。下面 _pow2 / n_exact 与 analyze_backbone.py 的同名函数逐字相同
# （那里又照抄 r3_designs.py 的同一算法）：精确非中心 t，配对 t，双侧 α=0.05，功效 0.8，NaN 安全。
DELTA = 0.002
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


_dz = os.path.join(HERE, 'r3_out', 'designs.csv')   # 算法自检：对 r3_designs.py 的输出复算 +0.002 所需种子数，必须相同
DESIGNS_CHECKED = os.path.exists(_dz)
if DESIGNS_CHECKED:
    _ref = pd.read_csv(_dz)
    for _, x in _ref[_ref.window == 611].iterrows():
        assert n_exact(x.sd_diff, DELTA) == int(x['n_0.002']), ('n_exact 与 r3_designs 不一致', x.design)


def pair(x, y):
    d = x - y; m, s = d.mean(), d.std(ddof=1)
    r = np.corrcoef(x, y)[0, 1]
    n = len(d)
    sc = sd_ci(s, n)
    ci = stats.t.interval(0.95, n - 1, loc=m, scale=s / math.sqrt(n)) if s > 0 else (m, m)   # 2026-10-13：增益均值的 t 区间
    return dict(mean=m, sd=s, sd_ci=sc, r=r, r_ci=r_ci(r, n), pos=int((d > 0).sum()),
                p=stats.ttest_1samp(d, 0).pvalue, ci=ci,
                n002=n_exact(s, DELTA) if s > 0 else None,
                n002_ci=(n_exact(sc[0], DELTA), n_exact(sc[1], DELTA)) if s > 0 else (None, None))


# 2026-10-13：主估计量之二，差值方差之比（补实验分析计划.md 第 3 节）
NBOOT, BOOT_SEED = 5000, 20261013
_BIDX = {}


def boot_idx(n):
    """所有比值共用同一组种子重抽样（固定种子），使各比值的自助区间来自同一批重抽样。"""
    if n not in _BIDX:
        _BIDX[n] = np.random.default_rng(BOOT_SEED).integers(0, n, (NBOOT, n))
    return _BIDX[n]


def var_ratio(dx, dy):
    """var(dx)/var(dy)，dx、dy 为同一组种子上的两个配对差（共享 base，彼此相关）。
    Pitman–Morgan：方差相等 ⇔ corr(dx+dy, dx−dy)=0，t = r_pm·√((n−2)/(1−r_pm²))，df=n−2，双侧；
    95% 区间由同一检验反解：比值 × [K−√(K²−1), K+√(K²−1)]，K = 1 + 2(1−r²)t²/(n−2)，r = corr(dx, dy)，t 为 df=n−2 的 0.975 分位
    （区间不含 1 ⇔ p < 0.05）；种子自助 95% 百分位区间作核对。dx 与 dy 逐位相同时比值记 1、检验不适用。"""
    n = len(dx)
    if np.array_equal(dx, dy):
        return dict(vr=1.0, pm_lo=1.0, pm_hi=1.0, p=np.nan, bs_lo=1.0, bs_hi=1.0, r=1.0)
    vx, vy = dx.var(ddof=1), dy.var(ddof=1)
    if vx == 0 or vy == 0:
        return dict(vr=np.nan, pm_lo=np.nan, pm_hi=np.nan, p=np.nan, bs_lo=np.nan, bs_hi=np.nan, r=np.nan)
    vr = vx / vy
    r = np.corrcoef(dx, dy)[0, 1]
    tc = stats.t.ppf(.975, n - 2)
    K = 1 + 2 * (1 - r ** 2) * tc ** 2 / (n - 2)
    q = math.sqrt(K * K - 1)
    rpm = np.corrcoef(dx + dy, dx - dy)[0, 1]
    p = 2 * stats.t.sf(abs(rpm) * math.sqrt((n - 2) / (1 - rpm ** 2)), n - 2) if abs(rpm) < 1 else 0.0
    I = boot_idx(n)
    bx, by = dx[I].var(axis=1, ddof=1), dy[I].var(axis=1, ddof=1)
    ok = by > 0
    bs = bx[ok] / by[ok]
    return dict(vr=vr, pm_lo=vr * (K - q), pm_hi=vr * (K + q), p=p, bs_lo=float(np.quantile(bs, .025)),
                bs_hi=float(np.quantile(bs, .975)), r=r)


def holm(ps):
    """Holm 逐步校正（单调化）；nan 不参与。"""
    ps = np.asarray(ps, float)
    adj = np.full(len(ps), np.nan)
    idx = [i for i in np.argsort(ps) if not np.isnan(ps[i])]
    m, run = len(idx), 0.0
    for k, i in enumerate(idx):
        run = max(run, min(1.0, (m - k) * ps[i]))
        adj[i] = run
    return adj


def table(V, title):
    say('\n' + title)
    say('  各臂均值（SD）：' + '，'.join('%s %.5f（%.5f）' % (k, V[k].mean(), V[k].std(ddof=1)) for k in ORDER))
    say('  %-8s %-11s %-9s %-21s %-8s %-18s %-7s %-8s' % ('臂−base', '增益均值', '配对差SD', 'SD 95%区间', 'SD/plain',
                                                     '相关 r（95%区间）', '为正', 't 检验p'))
    res = {k: pair(V[k], V['base']) for k in ORDER[1:]}
    for k in ORDER[1:]:
        q = res[k]
        say('  %-8s %+.5f   %.5f   [%.5f, %.5f]   %.3f    %+.3f [%+.2f, %+.2f]  %d/%d    %.2g'
            % (k, q['mean'], q['sd'], q['sd_ci'][0], q['sd_ci'][1], q['sd'] / res['plain']['sd'], q['r'],
               q['r_ci'][0], q['r_ci'][1], q['pos'], n, q['p']))
    say('  2×2（配对差 SD / 逐种子相关）：        掩码流不对齐            掩码流对齐')
    say('    初值不对齐                      plain  %.5f / %+.3f   stream %.5f / %+.3f'
        % (res['plain']['sd'], res['plain']['r'], res['stream']['sd'], res['stream']['r']))
    say('    初值对齐                        init   %.5f / %+.3f   full   %.5f / %+.3f'
        % (res['init']['sd'], res['init']['r'], res['full']['sd'], res['full']['r']))
    # 2026-10-13：次要量——增益均值的 t 区间、检出 +0.002 所需种子数
    say('  增益均值的 t 95%% 区间；检出 +0.002 所需种子数（精确非中心 t%s；方括号为配对差 SD 取卡方区间两端时）：'
        % ('，算法已对 r3_out/designs.csv 复算核对' if DESIGNS_CHECKED else ''))
    for k in ORDER[1:]:
        q = res[k]
        say('    %-7s [%+.5f, %+.5f]   +0.002 需 %s [%s, %s]' % (k, q['ci'][0], q['ci'][1], fmt_n(q['n002']),
                                                            fmt_n(q['n002_ci'][0]), fmt_n(q['n002_ci'][1])))
    return res


# 2026-10-13：预先指定的比值（补实验分析计划.md 第 3 节）。前 4 个进 Holm；plain/full 只作参照（16 个种子的值即 #55 的方差缩减）。
PRIMARY = (('plain', 'init', '只对齐初值，掩码流仍错开'), ('plain', 'stream', '只对齐随机数流，初值仍错开'),
           ('init', 'full', '初值已对齐，再对齐随机数流'), ('stream', 'full', '随机数流已对齐，再对齐初值'))
REFERENCE = (('plain', 'full', '两步都做；参照，不进 Holm'),)


def _ln(v):
    return math.log(v) if v == v and v > 0 else float('nan')


def ratio_block(V):
    D = {k: V[k] - V['base'] for k in ORDER[1:]}
    say('\n差值方差之比 var(d_x)/var(d_y)，d = 臂 − base（611 天，n = %d）。主区间：Pitman–Morgan 反解的 95%% 区间（不含 1 ⇔ p<0.05）；'
        'p：Pitman–Morgan（双侧）；Holm：前 4 个比值；自助：%d 次种子重抽样（种子 %d，各比值共用）' % (len(V['base']), NBOOT, BOOT_SEED))
    rows = [(x, y, note, var_ratio(D[x], D[y])) for x, y, note in PRIMARY + REFERENCE]
    hp = holm([q['p'] for _, _, _, q in rows[:len(PRIMARY)]])
    for i, (x, y, note, q) in enumerate(rows):
        q['holm'] = hp[i] if i < len(PRIMARY) else np.nan
        say('  %-6s / %-6s %8.2f（SD 之比 %5.2f）  PM 95%% [%.2f, %.2f]  p=%.2g  Holm p=%s  自助 95%% [%.2f, %.2f]  两差值相关 %+.2f（%s）'
            % (x, y, q['vr'], math.sqrt(q['vr']) if q['vr'] == q['vr'] else float('nan'), q['pm_lo'], q['pm_hi'], q['p'],
               '-' if np.isnan(q['holm']) else '%.2g' % q['holm'], q['bs_lo'], q['bs_hi'], q['r'], note))
    L = {(x, y): _ln(q['vr']) for x, y, _, q in rows}
    LF = L[('plain', 'full')]
    if LF == LF and abs(LF) > 1e-12:
        say('  分解（仅描述，不检验）：ln(plain/full) = %.3f；只对齐初值 ln(plain/init) 占 %.0f%%，只对齐随机数流 ln(plain/stream) 占 %.0f%%；'
            '两项之和 − ln(plain/full) = %+.3f（≈ 0：两步的作用在 log 方差上可加；> 0：单做时作用重叠；< 0：单做都不够、合做才见效）'
            % (LF, 100 * L[('plain', 'init')] / LF, 100 * L[('plain', 'stream')] / LF, L[('plain', 'init')] + L[('plain', 'stream')] - LF))
    return rows


if n < 3:
    say('\n种子数 %d < 3，只列逐种子值（冒烟测试）：' % n)
    for k in ORDER:
        say('  %-6s 611 天 %s | 619 天 %s' % (k, ' '.join('%.5f' % v for v in V611[k]), ' '.join('%.5f' % v for v in V619[k])))
else:
    R611 = table(V611, '【611 天，主结果】各臂与同种子原版 MASTER 的配对比较（n = %d 个种子）' % n)
    RAT = ratio_block(V611)   # 2026-10-13
    say('\n臂与臂之间（611 天）：配对差 SD、相关')
    for x, y, note in (('init', 'plain', '同掩码流，初值不同'), ('stream', 'plain', '同初值，掩码流不同'),
                       ('full', 'init', '同初值，掩码流不同'), ('full', 'stream', '同掩码流，初值不同'),
                       ('full', 'plain', '都不同')):
        q = pair(V611[x], V611[y])
        # 2026-10-13：加配对 t 的 p（各臂自身分布的一致性检查，补实验分析计划.md 第 2.4 节；不是等价检验）
        say('  %-6s − %-6s %+.5f  SD %.5f  r %+.3f  为正 %d/%d  t p=%.2g  （%s）' % (x, y, q['mean'], q['sd'], q['r'], q['pos'], n, q['p'], note))
    # 16 个种子的参照（只有已有臂有 16 个种子）
    say('\n参照：已有臂 16 个种子（611 天，w611 镜像）')
    v16 = {k: np.array([float(row(os.path.join(W611, EXIST[k][0], '%s_%d.csv' % (EXIST[k][1], s)))['RankIC'])
                        for s in range(16)]) for k in EXIST}
    for k in ('plain', 'full'):
        q = pair(v16[k], v16['base'])
        say('  %-6s − base  %+.5f  SD %.5f [%.5f, %.5f]  r %+.3f [%+.2f, %+.2f]  为正 %d/16  t p=%.2g'
            % (k, q['mean'], q['sd'], q['sd_ci'][0], q['sd_ci'][1], q['r'], q['r_ci'][0], q['r_ci'][1], q['pos'], q['p']))
    if SEEDS == list(range(16)):   # 2026-10-13：种子 0–15 时参照行与主表同一组数，逐位核对
        for k in EXIST:
            assert np.array_equal(v16[k], V611[k]), ('16 个种子的参照与主表不一致', k)
        say('  （种子为 0–15：参照行与主表的 plain、full、base 逐位相同，已核对）')
    # 2026-10-13：611 天统计量写入 {out}_stats.csv（台账与 verify_all 用）
    st = []
    for k in ORDER[1:]:
        q = R611[k]
        st.append(dict(kind='pair', x=k, y='base', n=n, mean=q['mean'], sd=q['sd'], sd_lo=q['sd_ci'][0], sd_hi=q['sd_ci'][1],
                       ci_lo=q['ci'][0], ci_hi=q['ci'][1], r=q['r'], r_lo=q['r_ci'][0], r_hi=q['r_ci'][1], pos=q['pos'], p_t=q['p'],
                       n_002=q['n002'], n_002_lo=q['n002_ci'][0], n_002_hi=q['n002_ci'][1]))
    for x, y, note, q in RAT:
        st.append(dict(kind='ratio', x=x, y=y, n=n, var_ratio=q['vr'], pm_lo=q['pm_lo'], pm_hi=q['pm_hi'], p_pm=q['p'],
                       p_holm=q['holm'], bs_lo=q['bs_lo'], bs_hi=q['bs_hi'], r_dd=q['r'], note=note))
    pd.DataFrame(st).to_csv(a.out + '_stats.csv', index=False)
    table(V619, '【619 天，仅供核对，不进论文】同一张表（已有臂用服务器原记录，新臂用结果文件）')
    say('nct 左尾 nan、改用 nct.sf 的次数：%d' % len(NAN_FIX))

df = pd.DataFrame({'seed': SEEDS, **{'%s_611' % k: V611[k] for k in ORDER}, **{'%s_619' % k: V619[k] for k in ORDER}})
df.to_csv(a.out + '_csi300.csv', index=False)
say('\n逐种子数据已写入 %s_csi300.csv' % a.out)
