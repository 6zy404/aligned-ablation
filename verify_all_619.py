"""独立重算：从原始结果文件出发，重新计算 数字台账.md 中的每个数字并逐条比对。
2026-10-11：本文件是切换 611 天之前 verify_all.py 的原样副本，只核对冻结的 619 天台账（数字台账_619天口径_20261010.md），须在 MASTER/ 下对原始输入运行；611 天台账由 verify_all.py（只在 w611/ 下运行）核对。
规则：不调用任何原分析脚本（analyze_* / final300 / ens_* / div_* / colas_check 等），计算全部在本文件重写；
期望值按台账原文的小数位数比对，超出四舍五入误差即「不一致」。输出 verify_report.csv。

2026-10-10（611 天切换）：可在 MASTER/（619 天原始文件）或 MASTER/w611/（611 天镜像）下运行，
  cd w611 && python ../verify_all.py
窗口天数从输入（daily_ic 的逐日行数）读出，并断言 MASTER/ 下为 619 天、w611/ 下为 611 天（首日 2020-07-01）。
随窗口变化的各节从当前目录读文件；以下各节一律从本文件所在的 MASTER/ 读原始文件，与 cwd 无关：
  · #24 SWA 及「骨架 SWA 回收集成收益」：SWA 平均权重从未保存，只有 619 天的 swa_RankIC / swa_IC，
    读原始 results_B/base_swa_* 与 results_csi300/base_*，标签注明「619 天」，不与 611 天数字混算；
  · #5–#9 旧协议（experiments.csv）：历史数字，标签注明「历史旧协议」；
  · #10 #11 的测试集 pickle 与权重（原始输入，不随窗口变）：预测全部 619 天，再按窗口取日子算指标。
某节缺输入文件时记一行「缺少文件」并继续其余各节；期望值仍为 619 天台账值（尚未更新）。
2026-10-10（复核者意见）：① 有「缺少文件」行时退出码为 1，「共核对」汇总行末尾加计缺少文件数（repro_check.py 据此判失败）；
  ② 从 cwd 读、由别的脚本产出的文件，逐个在本进程内证明与 cwd 的 daily_ic 同窗口（见「窗口核验」、#42、#43、#50）；
  ③ n_exact 与 #18 的非中心 t 功效对 scipy 左尾 NaN 做保护；④ 集成均值与回测均值一律按 float64 累加。"""
import itertools, math, os, re, sys
import numpy as np, pandas as pd
from scipy import stats

BS = 'backup_server'
T7 = ['gru158', 'lstm158', 'transformer158', 'gru221', 'lstm221', 'transformer221', 'base']
OUT = []

# 2026-10-10：原始目录（本文件所在的 MASTER/）与当前目录的窗口。只允许在 MASTER/ 或 MASTER/w611/ 下运行。
ROOT = os.path.dirname(os.path.abspath(__file__))
RBS = os.path.join(ROOT, BS)            # 原始 619 天的 backup_server
_cwd = os.path.normcase(os.path.abspath(os.getcwd()))
if _cwd == os.path.normcase(ROOT):
    N_EXP, D0_EXP = 619, '2020-06-17'
elif _cwd == os.path.normcase(os.path.join(ROOT, 'w611')):
    N_EXP, D0_EXP = 611, '2020-07-01'
else:
    sys.exit('verify_all.py 只能在 %s 或其下的 w611/ 中运行（当前目录 %s）' % (ROOT, os.getcwd()))


class _sec:
    """2026-10-10：每一节包在 `with _sec(台账号):` 里。某节读不到输入文件（FileNotFoundError）时，
    记一行「缺少文件」并跳过该节余下部分，其余各节照常；其他异常（含断言失败）照常抛出。
    （2026-10-10：有缺少文件行时，全部跑完、写出报告后以退出码 1 结束。）"""
    def __init__(self, item): self.item = item
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if et is not None and issubclass(et, FileNotFoundError):
            OUT.append((self.item, '缺少文件：%s' % (getattr(ev, 'filename', None) or ev), '—', '—', '缺少文件'))
            return True
        return False


def tol_of(exp):
    s = exp.strip().lstrip('+').replace('−', '-')
    if 'e' in s.lower():                                   # 科学计数：按有效数字
        mant, ex = s.lower().split('e'); sig = len(mant.replace('-', '').replace('.', '').lstrip('0'))
        return 0.5 * 10 ** (int(ex) - sig + 1)
    return 0.5 * 10 ** -(len(s.split('.')[1]) if '.' in s else 0)


def chk(item, label, got, exp):
    e = float(exp.replace('−', '-').lstrip('+'))
    ok = abs(got - e) <= tol_of(exp) + 1e-12
    OUT.append((item, label, exp, '%.6g' % got, 'OK' if ok else '**不一致**'))


def chk_range(item, label, got, lo, hi, exp_text):
    OUT.append((item, label, exp_text, '%.6g' % got, 'OK' if lo <= got <= hi else '**不一致**'))


def res(U, tag, s): return pd.read_csv('%s/results_%s/%s_%d.csv' % (BS, U, tag, s)).iloc[0]


def mat(U, metric): return pd.DataFrame({t: [float(res(U, t, s)[metric]) for s in range(16)] for t in T7})


def n_approx(sd, dd):   # 原脚本所用近似（只计单尾、中心 t）
    return next(n for n in range(3, 5000) if 1 - stats.t.cdf(stats.t.ppf(.975, n - 1) - dd / (sd / math.sqrt(n)), n - 1) >= .8)


def _pow2(tc, df, nc):  # 2026-10-10：双尾非中心 t 功效。scipy 1.17 的 nct.cdf 在 nc 较大时左尾会返回 NaN（且随 nc 末位跳变），
    up, lo = 1 - stats.nct.cdf(tc, df, nc), stats.nct.cdf(-tc, df, nc)   # 原写法把 NaN 当成「未到 80%」，结果随输入末位而变
    assert not np.isnan(up), ('nct 右尾 NaN', tc, df, nc)
    if np.isnan(lo):    # 左尾 ≤ P(T<0) = Φ(−nc)，nc>3 时 <0.0014，可忽略：取 0；并断言取 0 与取上界 Φ(−nc) 的判定相同
        assert nc > 3 and (up >= .8) == (up + stats.norm.cdf(-nc) >= .8), ('nct 左尾 NaN 且不可忽略', tc, df, nc)
        lo = 0.0
    return up + lo


def n_exact(sd, dd):    # 精确：非中心 t，双尾
    for n in range(3, 5000):
        df, tc, nc = n - 1, stats.t.ppf(.975, n - 1), dd / (sd / math.sqrt(n))
        if _pow2(tc, df, nc) >= .8: return n   # 2026-10-10：改用 NaN 安全的 _pow2


def dm_p(d, L=5):
    d = np.asarray(d, float); n = len(d); e = d - d.mean()
    g = [np.dot(e[k:], e[:n - k]) / n for k in range(L + 1)]
    lrv = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    return 2 * stats.norm.sf(abs(d.mean() / math.sqrt(lrv / n)))


def welch(x, m2, s2, n2):
    v1, v2 = np.var(x, ddof=1) / len(x), s2 ** 2 / n2
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x) - 1) + v2 ** 2 / (n2 - 1))
    return 2 * stats.t.sf(abs(np.mean(x) - m2) / math.sqrt(v1 + v2), df)


M = {U: mat(U, 'RankIC') for U in ('csi300', 'csi800')}
MI = {U: mat(U, 'IC') for U in ('csi300', 'csi800')}

# 2026-10-10：窗口天数取自输入（逐日 IC 文件 seed 0 的行数与首日），不再写死 619
_g0 = pd.read_csv('%s/daily_ic/csi300_base.csv' % BS); _g0 = _g0[_g0.seed == 0]
N_DAYS, D0 = len(_g0), str(_g0.date.iloc[0])
assert (N_DAYS, D0) == (N_EXP, D0_EXP), '窗口天数/首日 %d/%s 与目录应有的 %d/%s 不符' % (N_DAYS, D0, N_EXP, D0_EXP)
print('窗口：%d 天，首日 %s（当前目录 %s）；SWA 与历史项读原始目录 %s' % (N_DAYS, D0, os.getcwd(), ROOT), flush=True)


def _npz_win(z):   # 2026-10-10：预测 npz 的天数必须等于当前窗口；镜像 npz 另带 dates，再核首日
    assert len(z['cut']) - 1 == N_DAYS and ('dates' not in z.files or (len(z['dates']) == N_DAYS and str(z['dates'][0]) == D0)), \
        'npz 天数 %d 与窗口 %d 不符' % (len(z['cut']) - 1, N_DAYS)


# ---------- 窗口核验（2026-10-10，复核者意见：从 cwd 读、由别的脚本产出的文件，须在本进程内证明与 cwd 的 daily_ic 同窗口）
# · 七个模型的结果文件：逐种子 RankIC、IC 必须等于 cwd 的 daily_ic 逐日均值（1e-9；#20 节另有同一断言，这里提前做，不依赖节的顺序）；
# · 其余结果目录（results_B/B800/S/SI/E/X/D/F 与 results_seedchk）：cwd 下没有它们的逐日文件，改与 MASTER/preds/{U}_{tag}_daily.csv
#   按当前窗口（首日 D0、共 N_DAYS 天）切出的逐日均值比，RankIC 与 IC 都须在 _WIN_TOL 以内。2026-10-10 实测：本窗口内之差
#   MASTER/ 最大 8.5e-7（服务器记录 vs 本机重推断）、w611/ 最大 1e-16；同一文件换成另一窗口，600 个文件中差最小的也有 1.44e-5。
#   故 3e-6 能逐个文件分清 619 / 611，不是放宽已有容差。
# · ens_*_preds.npz 见 _npz_win（天数、首日）与 #42；D_pairs.csv 见 #43；analyze_bootstrap_rates.csv 见 #50。
# 本节只断言、不加报告行；读不到文件时记「缺少文件」行（退出码 1）。
_WIN_TOL = 3e-6
_nwin = 0
for U in ('csi300', 'csi800'):
    with _sec('窗口核验'):
        for t in T7:
            g = pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U, t))
            for s in range(16):
                h = g[g.seed == s]
                assert len(h) == N_DAYS and str(h.date.iloc[0]) == D0 and abs(h.RIC.mean() - M[U][t][s]) < 1e-9 and abs(h.IC.mean() - MI[U][t][s]) < 1e-9, \
                    ('窗口核验：结果文件与 daily_ic 不同窗口', U, t, s)
                _nwin += 1
_WIN_SETS = []
for U, B_, S_, SI_, E_, X_, D_ in (('csi300', 'results_B', 'results_S300', 'results_SI300', 'results_E300', 'results_X300', 'results_D300'),
                                   ('csi800', 'results_B800', 'results_S800', 'results_SI800', 'results_E800', 'results_X800', 'results_D800')):
    for d, ts in ((B_, ('graph_gat', 'graph_gat_rand')), (S_, ('graph_gat_rand1', 'graph_gat_rand2')), (SI_, ('graph_gat_si', 'graph_gat_rand_si')),
                  (E_, ('base_ffn', 'base_ffn_si')), (X_, ('base_ind_si', 'graph_gat_fixed_si')), (D_, ('base_dm',))):
        _WIN_SETS += [(U, '%s/%s' % (BS, d), t, list(range(16))) for t in ts]
_WIN_SETS += [('csi300', BS + '/results_F', 'gru158_Fo%d' % o, list(range(8)) if o == 0 else [0]) for o in range(8)]
_WIN_SETS += [('csi300', 'results_seedchk', 'gru158_seedchk', None)]   # 种子取 seedchk_seeds.txt 加 seed 0
for U, d, t, seeds in _WIN_SETS:
    with _sec('窗口核验'):
        if seeds is None: seeds = [0] + [int(s) for s in open('seedchk_seeds.txt').read().split()]
        g = pd.read_csv(os.path.join(ROOT, 'preds', '%s_%s_daily.csv' % (U, t))); g = g[g.date >= D0]
        for s in seeds:
            h = g[g.seed == s]; r = pd.read_csv('%s/%s_%d.csv' % (d, t, s)).iloc[0]
            assert len(h) == N_DAYS and str(h.date.iloc[0]) == D0 and abs(float(r.RankIC) - h.RIC.mean()) < _WIN_TOL and abs(float(r.IC) - h.IC.mean()) < _WIN_TOL, \
                ('窗口核验：结果文件与当前窗口不符', d, t, s, float(r.RankIC) - h.RIC.mean(), float(r.IC) - h.IC.mean())
            _nwin += 1
print('窗口核验：%d 个结果文件的 RankIC/IC 与当前 %d 天窗口一致' % (_nwin, N_DAYS), flush=True)

# ---------- #17 协议核验（两个股票池）
with _sec('#17'):
    for U in ('csi300', 'csi800'):
        bad = 0
        for t in T7:
            for s in range(16):
                r = res(U, t, s)
                ep = [int(x) for x in re.findall(r'^Epoch (\d+),', open('%s/results_%s/%s_%d.log' % (BS, U, t, s), encoding='utf-8', errors='ignore').read(), re.M)]
                bad += not (r['universe'] == U and int(r['n_epoch']) == 25 and ep == list(range(25)))
        chk('#17', '%s 112 次中协议不符（universe/25 轮/轮次连续）的个数' % U, bad, '0')

# ---------- #1 #13 方差谱
with _sec('#1 #13'):
    for U, item, sd_lo, sd_hi, mu_lo, mu_hi, r_sd, r_mu in (('csi300', '#1', '0.00288', '0.00460', '0.0526', '0.0686', '1.6', '1.3'),
                                                            ('csi800', '#13', '0.00274', '0.00489', '0.04771', '0.05832', '1.8', '1.2')):
        sd, mu = M[U].std(ddof=1), M[U].mean()
        chk(item, '%s 最小 SD' % U, sd.min(), sd_lo); chk(item, '%s 最大 SD' % U, sd.max(), sd_hi)
        chk(item, '%s 最小均值' % U, mu.min(), mu_lo); chk(item, '%s 最大均值' % U, mu.max(), mu_hi)
        chk(item, '%s SD 倍数' % U, sd.max() / sd.min(), r_sd); chk(item, '%s 均值倍数' % U, mu.max() / mu.min(), r_mu)
    chk('#13', 'CSI800 MASTER SD', M['csi800']['base'].std(ddof=1), '0.00489')

# ---------- #2 #2b 功效表（配对差值 SD）
EXP2 = {'csi300': {0.002: ('10', '80', '47'), 0.004: ('5', '22', '14'), 0.006: ('4', '11', '8'), 0.010: ('3', '6', '4')},
        'csi800': {0.002: ('12', '65', '28'), 0.004: ('5', '18', '9'), 0.006: ('4', '9', '6'), 0.010: ('3', '5', '4')}}
EXACT = {}
with _sec('#2 #2b'):
    for U, item in (('csi300', '#2'), ('csi800', '#2b')):
        X = M[U]; dsd, ratio, pr = [], [], []
        for a, b in itertools.combinations(T7, 2):
            s = (X[b] - X[a]).std(ddof=1); dsd.append(s)
            ratio.append(s / ((X[a].std(ddof=1) + X[b].std(ddof=1)) / 2)); pr.append(np.corrcoef(X[a], X[b])[0, 1])
        for dd, (lo, hi, md) in EXP2[U].items():
            na = [n_approx(s, dd) for s in dsd]; ne = [n_exact(s, dd) for s in dsd]
            chk(item, '%s Δ=%.3f 所需种子 最少' % (U, dd), min(na), lo); chk(item, '%s Δ=%.3f 最多' % (U, dd), max(na), hi)
            chk(item, '%s Δ=%.3f 中位' % (U, dd), np.median(na), md)
            EXACT[(U, dd)] = (min(ne), int(np.median(ne)), max(ne))
        chk(item, '%s 差值SD/单配置SD 中位' % U, np.median(ratio), '1.20' if U == 'csi300' else '0.97')
        if U == 'csi300':
            chk(item, 'csi300 比值最小', min(ratio), '0.59'); chk(item, 'csi300 比值最大', max(ratio), '1.54')
            chk(item, 'csi300 跨配置 Pearson 均值', np.mean(pr), '0.278')

# ---------- #3 #22 输入维度（RankIC / IC）
with _sec('#3 #22'):
    for U, arch, d_exp, n_exp, p_exp in (('csi300', 'transformer', '+0.0099', '16', '5.5e-9'), ('csi300', 'gru', None, None, '0.34'),
                                         ('csi300', 'lstm', None, None, '0.63'), ('csi800', 'transformer', '+0.00533', '14', '7.4e-6'),
                                         ('csi800', 'gru', '-0.00094', None, '0.29'), ('csi800', 'lstm', '-0.00078', None, '0.35')):
        a, b = M[U][arch + '221'], M[U][arch + '158']; d = a - b
        if d_exp: chk('#3', '%s %s 221−158 RankIC 差' % (U, arch), d.mean(), d_exp)
        if n_exp: chk('#3', '%s %s 更优个数' % (U, arch), (d > 0).sum(), n_exp)
        chk('#3', '%s %s 配对 t p' % (U, arch), stats.ttest_rel(a, b).pvalue, p_exp)
    for U, arch, d_exp, p_exp in (('csi800', 'transformer', '+0.00025', '0.72'), ('csi800', 'gru', '-0.00253', '0.0026'), ('csi300', 'transformer', '+0.00328', '0.0005')):
        a, b = MI[U][arch + '221'], MI[U][arch + '158']
        chk('#22', '%s %s 221−158 IC 差' % (U, arch), (a - b).mean(), d_exp); chk('#22', '%s %s IC 配对 t p' % (U, arch), stats.ttest_rel(a, b).pvalue, p_exp)

# ---------- #4 与作者对齐（直接读 performance.xlsx）
with _sec('#4'):
    X = pd.read_excel('model/performance.xlsx', header=None)
    assert str(X.iloc[10, 0]).startswith('Train & Test on opensource') and X.iloc[12, 3] == 'RankIC' and X.iloc[12, 11] == 'RankIC'
    # 期望值用台账修正后的 0.43 / 0.30（2026-09-15 更新；旧 0.39 / 0.27 是把 xlsx 的 ddof=0 std 当样本 SD 算的，见审计 #27）
    for U, col, m_exp, p_exp in (('csi300', 3, '0.06692', '0.43'), ('csi800', 11, '0.06075', '0.30')):
        au = X.iloc[13:18, col].astype(float).values
        chk('#4', '%s 作者 5 种子均值（从 xlsx 重算）' % U, au.mean(), m_exp)
        chk('#4', '%s 本项目 MASTER 均值' % U, M[U]['base'].mean(), '0.06860' if U == 'csi300' else '0.05832')
        chk('#4', '%s Welch p（作者 SD 取 ddof=1）' % U, welch(M[U]['base'].values, au.mean(), au.std(ddof=1), 5), p_exp)
        OUT.append(('#4', '%s xlsx 中 std 行口径' % U, '—', 'xlsx %.6f | ddof=1 %.6f | ddof=0 %.6f' % (float(X.iloc[19, col]), au.std(ddof=1), au.std(ddof=0)), '信息'))

# ---------- #18 种子 0–15 偏差
with _sec('#18'):
    seeds = [int(s) for s in open('seedchk_seeds.txt').read().split()]
    y = np.array([pd.read_csv('results_seedchk/gru158_seedchk_%d.csv' % s).RankIC.iloc[0] for s in seeds]); x = M['csi300']['gru158'].values
    chk('#18', '随机种子均值', y.mean(), '0.05268'); chk('#18', '随机种子 SD', y.std(ddof=1), '0.00330')
    chk('#18', '0–15 SD', x.std(ddof=1), '0.00351'); chk('#18', '均值差', y.mean() - x.mean(), '-0.00218')
    chk('#18', 'Brown-Forsythe p', stats.levene(y, x, center='median').pvalue, '0.855')
    chk('#18', 'Welch p', stats.ttest_ind(y, x, equal_var=False).pvalue, '0.157')
    v1, v2 = x.var(ddof=1) / 16, y.var(ddof=1) / 8; dfw = (v1 + v2) ** 2 / (v1 ** 2 / 15 + v2 ** 2 / 7); h = stats.t.ppf(.975, dfw) * math.sqrt(v1 + v2)
    chk('#18', '95% CI 下限', y.mean() - x.mean() - h, '-0.00529'); chk('#18', '95% CI 上限', y.mean() - x.mean() + h, '+0.00094')
    sp = math.sqrt((15 * x.var(ddof=1) + 7 * y.var(ddof=1)) / 22); df2, tc2 = 22, stats.t.ppf(.975, 22); se1 = math.sqrt(1 / 16 + 1 / 8)
    dmin = next(d for d in np.arange(0.01, 5, 0.001) if _pow2(tc2, df2, d / se1) >= .8)   # 2026-10-10：NaN 安全
    chk('#18', '最小可检出差', dmin * sp, '0.0044')
    chk('#18', '本机 seed 0 与服务器差（<1e-6）', abs(pd.read_csv('results_seedchk/gru158_seedchk_0.csv').RankIC.iloc[0] - x[0]) * 1e6, '0.5')

# ---------- #19 同种子跨配置相关
with _sec('#19'):
    rng = np.random.default_rng(12345)
    for U, m_exp, p_hi in (('csi300', '0.223', 0.003), ('csi800', '0.499', 0.001)):
        C = M[U].corr(method='spearman').values; iu = np.triu_indices(7, 1); obs = C[iu].mean()
        null = np.array([M[U].apply(lambda c: rng.permutation(c.values)).corr(method='spearman').values[iu].mean() for _ in range(5000)])
        chk('#19', '%s Spearman 21 对均值' % U, obs, m_exp)
        chk_range('#19', '%s 置换 p（5000 次，新随机数）' % U, (null >= obs).mean(), 0, p_hi, '≤%.3f' % p_hi)

# ---------- #20 #21 逐日检验
EXP20 = {('csi300', 'IC'): ('29', '28', '7'), ('csi300', 'RIC'): ('32', '31', '9'), ('csi800', 'IC'): ('23', '25', '8'), ('csi800', 'RIC'): ('41', '37', '16')}
with _sec('#20 #21'):
    for U in ('csi300', 'csi800'):
        D = {t: pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U, t)) for t in T7}
        for t in T7:
            for s in range(16):   # 逐日均值必须等于结果文件记录
                g = D[t][D[t].seed == s]; assert len(g) == N_DAYS and str(g.date.iloc[0]) == D0 and abs(g.RIC.mean() - M[U][t][s]) < 1e-9 and abs(g.IC.mean() - MI[U][t][s]) < 1e-9   # 2026-10-10：619 改为输入窗口天数
        for met in ('IC', 'RIC'):
            pt = pw = pd_ = n = 0
            for t in T7:
                S = {s: D[t][D[t].seed == s][met].values for s in range(16)}
                for a, b in itertools.combinations(range(16), 2):
                    d = S[a] - S[b]; n += 1
                    pt += stats.ttest_1samp(d, 0).pvalue < .05; pw += stats.wilcoxon(d).pvalue < .05; pd_ += dm_p(d) < .05
            e = EXP20[(U, met)]
            chk('#20', '%s %s 朴素逐日 t 误判率%%' % (U, met), 100 * pt / n, e[0]); chk('#20', '%s %s Wilcoxon 误判率%%' % (U, met), 100 * pw / n, e[1])
            chk('#20', '%s %s DM-HAC 误判率%%' % (U, met), 100 * pd_ / n, e[2])
        A, B = D['transformer221'], D['transformer158']
        per = [A[A.seed == s].RIC.values - B[B.seed == s].RIC.values for s in range(16)]
        chk('#21', '%s Transformer 逐种子 DM 显著为正个数' % U, sum(dm_p(d) < .05 and d.mean() > 0 for d in per), '3' if U == 'csi300' else '1')
        chk('#21', '%s Transformer 逐种子朴素 t 显著为正个数' % U, sum(stats.ttest_1samp(d, 0).pvalue < .05 and d.mean() > 0 for d in per), '10' if U == 'csi300' else '6')

# ---------- #23 F
with _sec('#23'):
    F = lambda o, i: pd.read_csv('%s/results_F/gru158_Fo%d_%d.csv' % (BS, o, i)).iloc[0]
    Ig = pd.DataFrame([F(0, i) for i in range(8)]); Og = pd.DataFrame([F(o, 0) for o in range(8)])
    chk('#23', '(0,0) 与原 seed 0 之差 ×1e9', abs(Ig.RankIC.iloc[0] - M['csi300']['gru158'][0]) * 1e9, '0')
    for met, e in (('RankIC', ('0.00154', '0.00270', '0.00341', '0.33', '0.07', '1.62', '0.16')), ('IC', ('0.00165', '0.00105', '0.00224', '2.48', '0.50', '12.4', '0.25'))):
        base8 = (M if met == 'RankIC' else MI)['csi300']['gru158'].values[:8]
        vi, vo = Ig[met].var(ddof=1), Og[met].var(ddof=1); r = vi / vo
        chk('#23', '%s 只换初始化 SD' % met, math.sqrt(vi), e[0]); chk('#23', '%s 只换顺序 SD' % met, math.sqrt(vo), e[1])
        chk('#23', '%s 两者同时 SD（seed 0–7）' % met, base8.std(ddof=1), e[2]); chk('#23', '%s 方差比' % met, r, e[3])
        chk('#23', '%s 方差比 CI 下' % met, r / stats.f.ppf(.975, 7, 7), e[4]); chk('#23', '%s 方差比 CI 上' % met, r / stats.f.ppf(.025, 7, 7), e[5])
        chk('#23', '%s F 检验 p' % met, 2 * min(stats.f.cdf(r, 7, 7), stats.f.sf(r, 7, 7)), e[6])
    chk('#23', '初始化组均值', Ig.RankIC.mean(), '0.0598'); chk('#23', '顺序组均值', Og.RankIC.mean(), '0.0576')
    chk('#23', 'seed 0–7 均值', M['csi300']['gru158'][:8].mean(), '0.0551')

# ---------- #24 #25 #26 统一协议重跑
# 2026-10-10：SWA 平均权重从未保存，swa_RankIC / swa_IC 只在 619 天上算过（台账 #24 保持 619 天）。
# #24 一律从 MASTER/ 原始目录读 results_B/base_swa_* 与 results_csi300/base_*（均 619 天），与 cwd 无关，标签注明「619 天」；
# #25 #26 随窗口变，仍从当前目录读。
def _tag_rows(n0, suffix):   # 2026-10-10：给自 n0 行起新增各行的标签加注（619 天 / 历史旧协议）
    OUT[n0:] = [(a, b + suffix, c, d, e) for a, b, c, d, e in OUT[n0:]]


RB619 = lambda d, t: pd.DataFrame([pd.read_csv(os.path.join(RBS, d, '%s_%d.csv' % (t, s))).iloc[0] for s in range(16)])
_n0 = len(OUT)
with _sec('#24'):
    sw, b619 = RB619('results_B', 'base_swa'), RB619('results_csi300', 'base')
    _g = pd.read_csv(os.path.join(RBS, 'daily_ic', 'csi300_base.csv'))   # 防呆：原始 base 记录必须是原始 619 天逐日 RankIC 的均值
    assert all(len(_g[_g.seed == s]) == 619 and abs(_g[_g.seed == s].RIC.mean() - b619.RankIC.values[s]) < 1e-9 for s in range(16))
    base619 = b619.RankIC.values.astype(float)
    chk('#24', 'SWA 最终权重 vs 基线 最大差 ×1e9', np.abs(sw.RankIC.values - base619).max() * 1e9, '0')
    d = sw.swa_RankIC.astype(float).values - sw.RankIC.values
    chk('#24', 'SWA 效应', d.mean(), '+0.00049'); chk('#24', 'SWA 更优个数', (d > 0).sum(), '8')
    chk('#24', 'SWA t p', stats.ttest_1samp(d, 0).pvalue, '0.54'); chk('#24', 'SWA Wilcoxon p', stats.wilcoxon(d).pvalue, '0.98')
    for n, e in ((3, '+0.00177'), (5, '+0.00166'), (8, '+0.00081')): chk('#24', 'SWA 前 %d 种子均值' % n, d[:n].mean(), e)
    di = sw.swa_IC.astype(float).values - sw.IC.values; chk('#24', 'SWA IC 效应', di.mean(), '+0.00164'); chk('#24', 'SWA IC p', stats.ttest_1samp(di, 0).pvalue, '0.094')
_tag_rows(_n0, '（619 天，原始文件）')
with _sec('#25 #26'):
    RB = lambda t: pd.DataFrame([pd.read_csv('%s/results_B/%s_%d.csv' % (BS, t, s)).iloc[0] for s in range(16)])
    gt, rd = RB('graph_gat'), RB('graph_gat_rand')
    base, baseI = M['csi300']['base'].values, MI['csi300']['base'].values
    d = gt.RankIC.values - base
    chk('#25', 'GAT−基线', d.mean(), '+0.00255'); chk('#25', 'GAT 更优个数', (d > 0).sum(), '13')
    chk('#25', 'GAT t p', stats.ttest_1samp(d, 0).pvalue, '0.19'); chk('#25', 'GAT Wilcoxon p', stats.wilcoxon(d).pvalue, '0.105')
    chk('#25', 'GAT 符号检验 p', stats.binomtest(int((d > 0).sum()), 16).pvalue, '0.021')
    chk('#25', 'GAT 前 3 种子', d[:3].mean(), '+0.00459'); chk('#25', 'GAT 前 5 种子', d[:5].mean(), '+0.00355')
    dI = gt.IC.values - baseI; chk('#25', 'GAT IC 差', dI.mean(), '+0.00331'); chk('#25', 'GAT IC t p', stats.ttest_1samp(dI, 0).pvalue, '0.040')
    chk('#25', 'GAT 与基线同种子相关', np.corrcoef(gt.RankIC, base)[0, 1], '-0.29')
    chk('#25', 'GAT λ 最小', gt.lam.min(), '0.156'); chk('#25', 'GAT λ 最大', gt.lam.max(), '0.179')
    chk_range('#25', '按此效应所需种子（近似法）', n_approx(d.std(ddof=1), d.mean()), 65, 75, '约 70')
    OUT.append(('#25', '按此效应所需种子（精确法）', '—', str(n_exact(d.std(ddof=1), d.mean())), '信息'))
    d = gt.RankIC.values - rd.RankIC.values
    chk('#26', '真实图−随机图', d.mean(), '+0.00249'); chk('#26', '真>随 个数', (d > 0).sum(), '16')
    chk('#26', '真−随 t p', stats.ttest_1samp(d, 0).pvalue, '6.7e-6'); chk('#26', '真−随 差值 SD', d.std(ddof=1), '0.00148')
    dI = gt.IC.values - rd.IC.values; chk('#26', '真−随 IC', dI.mean(), '+0.00243'); chk('#26', '真−随 IC p', stats.ttest_1samp(dI, 0).pvalue, '5.8e-6')
    d2 = rd.RankIC.values - base; chk('#26', '随机图−基线', d2.mean(), '+0.00007'); chk('#26', '随−基 p', stats.ttest_1samp(d2, 0).pvalue, '0.97')
    chk('#26', '真−基 差值 SD', (gt.RankIC.values - base).std(ddof=1), '0.0075')
    chk('#26', '真~随 同种子相关', np.corrcoef(gt.RankIC, rd.RankIC)[0, 1], '0.951')
    chk('#26', 'λ 真实图均值', gt.lam.mean(), '0.165'); chk('#26', 'λ 随机图均值', rd.lam.mean(), '0.131')

# ---------- #5–#9 旧协议（experiments.csv，n_epoch==40）
# 2026-10-10：历史数字（旧协议，不随窗口切换），一律读 MASTER/ 原始目录的 experiments.csv，标签注明「历史旧协议」
_n0 = len(OUT)
with _sec('#5–#9'):
    E = pd.read_csv(os.path.join(ROOT, 'experiments.csv')); E = E[E.n_epoch == 40]
    P = E.pivot_table(index='seed', columns='tag', values='RankIC')
    d = (P['graph'] - P['base']).dropna(); chk('#5', '标量图 n=%d 差' % len(d), d.mean(), '+0.00008'); chk('#5', '标量图更优个数', (d > 0).sum(), '3')
    d = (P['graph_gat'] - P['base']).dropna(); chk('#6', '旧 GAT n=%d 差' % len(d), d.mean(), '+0.00233'); chk('#6', '旧 GAT p', stats.ttest_1samp(d, 0).pvalue, '0.147')
    chk('#9', '旧 GAT 前 5 种子', d.values[:5].mean(), '+0.00522'); chk('#9', '旧 GAT 缩水%', (1 - d.mean() / d.values[:5].mean()) * 100, '55')
    Q = P[['base', 'graph_gat', 'graph_gat_rand']].dropna()
    chk('#7', '旧 真−随（共同 %d 种子）' % len(Q), (Q.graph_gat - Q.graph_gat_rand).mean(), '+0.00207')
    chk('#7', '旧 真−随 更优个数', ((Q.graph_gat - Q.graph_gat_rand) > 0).sum(), '7')
    chk('#7', '旧 真−随 p', stats.ttest_1samp(Q.graph_gat - Q.graph_gat_rand, 0).pvalue, '0.17')
    chk('#7', '旧 真−基', (Q.graph_gat - Q.base).mean(), '+0.00440'); chk('#7', '旧 随−基', (Q.graph_gat_rand - Q.base).mean(), '+0.00233')
    chk('#7', '旧 真~随 相关', np.corrcoef(Q.graph_gat, Q.graph_gat_rand)[0, 1], '0.663')
    S = E[E.tag == 'base_swa'].sort_values('seed'); ds = (pd.to_numeric(S.swa_RankIC) - S.RankIC).values
    chk('#8', '旧 SWA 效应', ds.mean(), '+0.00099'); chk('#8', '旧 SWA p', stats.ttest_1samp(ds, 0).pvalue, '0.105')
    chk('#9', '旧 SWA 前 3 种子', ds[:3].mean(), '+0.00302'); chk('#9', '旧 SWA 缩水%', (1 - ds.mean() / ds[:3].mean()) * 100, '67')
    chk('#9', '旧 SWA n=3 功效分析所需种子', n_approx(ds[:3].std(ddof=1), ds[:3].mean()), '5')
    chk('#9', '旧 SWA n=16 功效分析所需种子', n_approx(ds.std(ddof=1), ds.mean()), '45')
_tag_rows(_n0, '（历史旧协议，原始文件）')

# ---------- #10 #11 集成与多样性（重新预测；scipy 独立实现 RankIC）
# 2026-10-10：测试集 pickle 与权重是原始输入，从 MASTER/ 原始目录读（w611/ 下没有 data/ 与权重）。qlib 连同 06-17..06-30
# 的回看补齐日一起预测，故 days 恒为 619 天；#10 #11 只在当前窗口（首日 D0，共 N_DAYS 天）的日子上算。
# 「骨架 SWA 回收集成收益」：分子是 619 天的 SWA 效应，分母也一律取全部 619 天上的集成提升，不与 611 天混算。
with _sec('#10 #11'):
    import torch
    from master import MASTERModel
    import pickle
    dl = pickle.load(open(os.path.join(ROOT, 'data/opensource/csi300_dl_test.pkl'), 'rb'))
    mm = MASTERModel(d_feat=158, d_model=256, t_nhead=4, s_nhead=2, T_dropout_rate=0.5, S_dropout_rate=0.5, beta=5,
                     gate_input_start_index=158, gate_input_end_index=221, n_epochs=1, lr=1e-5, GPU=0, seed=0,
                     train_stop_loss_thred=0.95, save_path='model', save_prefix='x', use_graph=False)
    _ldr = mm._init_data_loader(dl, shuffle=False, drop_last=False)
    days = [(torch.squeeze(b, 0)[:, :, 0:-1].float(), torch.squeeze(b, 0)[:, -1, -1].numpy()) for b in _ldr]
    _ddates = [str(pd.Timestamp(x).date()) for x in _ldr.sampler.day_dates]   # 与 batch 严格对齐的日期
    W = [k for k, x in enumerate(_ddates) if x >= D0]                           # 当前窗口内的日子
    assert len(days) == len(_ddates) == 619 and len(W) == N_DAYS and _ddates[W[0]] == D0 and W[-1] == len(days) - 1, (len(days), len(W), _ddates[W[0]])


    def sp_day(p, l):
        ok = ~(np.isnan(p) | np.isnan(l)); return stats.spearmanr(p[ok], l[ok])[0]


    Pd = []
    for s in range(16):
        mm.load_param(os.path.join(RBS, 'model', 'csi300_opensource_base_%d.pkl' % s)); mm.model.eval()
        with torch.no_grad(): Pd.append([mm.model(f.to(mm.device), None).cpu().numpy().ravel() for f, _ in days])
        print('  预测 seed %d' % s, flush=True)
    R1 = np.array([[sp_day(Pd[s][k], days[k][1]) for k in range(len(days))] for s in range(16)])   # 逐种子逐日（全部 619 天）
    single = R1[:, W].mean(1)
    # 2026-10-11（作者确认，与 verify_all.py 统一）：原为 0.5±0.05 的点值检查，结果随运行环境变（GPU 0.541、CPU 0.557），
    # 台账 #16 只给出界「<1e-6」，故改为界检查 [0, 1)（×1e6）。
    chk_range('#10', '单模型重算 vs 记录 最大差 ×1e6（台账 #16：<1e-6）', np.abs(single - M['csi300']['base'].values).max() * 1e6, 0, 1 - 1e-12, '<1')
    ens = [np.mean([Pd[s][k] for s in range(16)], 0, dtype=np.float64) for k in range(len(days))]   # 2026-10-10：float32 预测按 float64 累加
    rk = [np.mean([pd.Series(Pd[s][k]).rank(pct=True).values for s in range(16)], 0) for k in range(len(days))]
    Re = np.array([sp_day(ens[k], days[k][1]) for k in range(len(days))]); Rr = np.array([sp_day(rk[k], days[k][1]) for k in range(len(days))])
    e16, r16 = Re[W].mean(), Rr[W].mean()
    chk('#10', '16 模型集成 RankIC', e16, '0.07729'); chk('#10', '集成提升', e16 - single.mean(), '+0.00869')
    chk('#10', '集成提升 %', (e16 / single.mean() - 1) * 100, '12.7'); chk('#10', '秩归一化集成提升', r16 - single.mean(), '+0.00845')
    pair = [np.nanmean([stats.spearmanr(Pd[i][k], Pd[j][k])[0] for k in W]) for i, j in itertools.combinations(range(16), 2)]
    chk('#11', '两两预测秩相关均值', np.mean(pair), '0.724'); chk('#11', '最小', min(pair), '0.529'); chk('#11', '最大', max(pair), '0.801')
    _sw = RB619('results_B', 'base_swa')   # 619 天
    swa_share = (_sw.swa_RankIC.astype(float).values - _sw.RankIC.values).mean() / (Re.mean() - R1.mean(1).mean()) * 100
    chk('骨架', 'SWA 回收集成收益 %（619 天，原始文件）', swa_share, '6')

# ---------- #34 CSI800 随机图对照（独立重算：直接读结果文件，不用 analyze_B800.py）
with _sec('#34'):
    b8 = pd.DataFrame([res('csi800', 'base', s) for s in range(16)])
    g8 = pd.DataFrame([pd.read_csv('%s/results_B800/graph_gat_%d.csv' % (BS, s)).iloc[0] for s in range(16)])
    r8 = pd.DataFrame([pd.read_csv('%s/results_B800/graph_gat_rand_%d.csv' % (BS, s)).iloc[0] for s in range(16)])
    d34 = g8.RankIC.values.astype(float) - r8.RankIC.values.astype(float)
    p34 = g8.RankIC.values.astype(float) - b8.RankIC.values.astype(float)
    chk('#34', 'CSI800 真−随 均值', d34.mean(), '+0.00251')
    chk('#34', 'CSI800 真−随 更优个数', (d34 > 0).sum(), '16')
    chk('#34', 'CSI800 真−随 差值 SD', d34.std(ddof=1), '0.00122')
    chk('#34', 'CSI800 真 vs 随 同种子相关', np.corrcoef(g8.RankIC.astype(float), r8.RankIC.astype(float))[0, 1], '0.985')
    chk('#34', 'CSI800 真−MASTER 均值', p34.mean(), '+0.00200')
    chk('#34', 'CSI800 真−MASTER 更优个数', (p34 > 0).sum(), '10')
    chk('#34', 'CSI800 随−MASTER 均值', (r8.RankIC.values.astype(float) - b8.RankIC.values.astype(float)).mean(), '-0.00052')
    chk('#34', 'CSI800 匹配对照所需种子', n_exact(d34.std(ddof=1), d34.mean()), '5')
    chk('#34', 'CSI800 对普通基线所需种子', n_exact(p34.std(ddof=1), d34.mean()), '48')
    chk('#34', 'CSI800 门控 λ 真实图', g8.lam.astype(float).mean(), '0.1540')
    chk('#34', 'CSI800 门控 λ 随机图', r8.lam.astype(float).mean(), '0.1356')

# ---------- #32 #35 集成对比（独立重算：从 ens_compare*_preds.npz 用 pandas 的 spearman，
#            而 ens_compare.py 用的是 numpy 手写秩相关 —— 两套实现互相印证）
with _sec('#32 #35'):
    for U_, npz_, exp_ in (('csi300', 'ens_compare_preds.npz', ('#32', '0.07729', '0.08099', '0.07776', '+0.00323', '+0.00370')),
                           ('csi800', 'ens_compare_csi800_preds.npz', ('#35', '0.06669', '0.06871', '0.06593', '+0.00278', '+0.00203'))):
        z_ = np.load(npz_); lab_, cut_ = z_['labels'], z_['cut']; _npz_win(z_)
        dys_ = list(zip(cut_[:-1], cut_[1:]))
        ric_ = lambda pr: float(np.mean([pd.Series(pr[a:b]).corr(pd.Series(lab_[a:b]), method='spearman') for a, b in dys_]))
        e_ = {g: ric_(z_[g].mean(0, dtype=np.float64)) for g in ('base', 'real', 'rand')}   # 2026-10-10：集成均值显式 float64 累加
        it_ = exp_[0]
        chk(it_, '%s k=16 集成 MASTER' % U_, e_['base'], exp_[1])
        chk(it_, '%s k=16 集成 真实图' % U_, e_['real'], exp_[2])
        chk(it_, '%s k=16 集成 随机图' % U_, e_['rand'], exp_[3])
        chk(it_, '%s k=16 真−随' % U_, e_['real'] - e_['rand'], exp_[4])
        chk(it_, '%s k=16 真−MASTER' % U_, e_['real'] - e_['base'], exp_[5])

# ---------- #36 简易组合回测（独立重算：pandas nlargest 选股，paper_backtest.py 用的是 numpy argsort）
with _sec('#36'):
    for U_, npz_, exp_ in (('csi300', 'ens_compare_preds.npz', ('21.21', '24.48', '22.44', '+2.04')),       # 2026-09-24 按 #46 修正口径
                           ('csi800', 'ens_compare_csi800_preds.npz', ('25.11', '25.03', '22.64', '+2.38'))):
        z_ = np.load(npz_); lab_, cut_ = z_['labels'].astype(np.float64), z_['cut']; _npz_win(z_)   # 2026-10-10：float32 标签转 float64，回测均值按 float64 累加
        dys_ = list(zip(cut_[:-1], cut_[1:]))[::5]
        def ann_(pr):
            rs = []
            for a, b in dys_:   # 2026-09-24：先在全部股票里选，选中后收益缺失按当日均值计（不再先 dropna，审计清单 #44）
                df_ = pd.DataFrame({'p': pr[a:b], 'y': lab_[a:b]})
                mu_ = df_.y.mean()
                rs.append(df_.nlargest(30, 'p').y.fillna(mu_).mean() - mu_)
            return float((np.prod(1 + np.asarray(rs)) ** (252 / 5 / len(rs)) - 1) * 100)
        m_ = {g: np.mean([ann_(z_[g][s]) for s in range(16)]) for g in ('base', 'real', 'rand')}
        chk('#36', '%s 回测 MASTER 年化超额%%' % U_, m_['base'], exp_[0])
        chk('#36', '%s 回测 真实图 年化超额%%' % U_, m_['real'], exp_[1])
        chk('#36', '%s 回测 随机图 年化超额%%' % U_, m_['rand'], exp_[2])
        chk('#36', '%s 回测 真−随 年化超额差 pp' % U_, m_['real'] - m_['rand'], exp_[3])

# ---------- #37 分池配对检验与图一子集分布（独立重算：t 检验用公式手算，不调 scipy.ttest；子集用 itertools 穷举）
def _t2(d):   # 双侧单样本 t 检验 p 值（手算）
    n = len(d); t = d.mean() / (d.std(ddof=1) / math.sqrt(n))
    return 2 * stats.t.sf(abs(t), n - 1)
RK = lambda U_, d_, tag_: np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (BS, d_, tag_, s_)).RankIC.iloc[0]) for s_ in range(16)])
with _sec('#37'):
    for U_, rb_, e_ in (('csi300', 'results_B', ('6.7e-06', '1.68', '+0.00170', '+0.00328', '0.252', '0.092')),
                        ('csi800', 'results_B800', ('5.9e-07', '2.06', '+0.00186', '+0.00317', '0.270', '0.098'))):
        gr_, rn_, bs_ = RK(U_, rb_, 'graph_gat'), RK(U_, rb_, 'graph_gat_rand'), RK(U_, 'results_' + U_, 'base')
        dm_, dp_ = gr_ - rn_, gr_ - bs_
        ci_ = stats.t.interval(0.95, 15, loc=dm_.mean(), scale=dm_.std(ddof=1) / 4)
        chk('#37', '%s 真−随 t 检验 p（手算）' % U_, _t2(dm_), e_[0])
        chk('#37', '%s 真−随 效应量 dz' % U_, dm_.mean() / dm_.std(ddof=1), e_[1])
        chk('#37', '%s 真−随 95%%CI 下限' % U_, ci_[0], e_[2])
        chk('#37', '%s 真−随 95%%CI 上限' % U_, ci_[1], e_[3])
        sub3_ = np.array([dp_[list(c_)].mean() for c_ in itertools.combinations(range(16), 3)])
        sub8_ = np.array([dp_[list(c_)].mean() for c_ in itertools.combinations(range(16), 8)])
        chk('#37', '%s 真−MASTER n=3 子集为负比例' % U_, (sub3_ < 0).mean(), e_[4])
        chk('#37', '%s 真−MASTER n=8 子集为负比例' % U_, (sub8_ < 0).mean(), e_[5])
        chk('#37', '%s 真−随 n=3 子集为负比例' % U_, (np.array([dm_[list(c_)].mean() for c_ in itertools.combinations(range(16), 3)]) < 0).mean(), '0')
        chk('#37', '%s 子集均值的平均 = 全体均值（无偏）' % U_, sub3_.mean() - dp_.mean(), '0.0000000')
    a3_, a8_ = RK('csi300', 'results_B', 'graph_gat') - RK('csi300', 'results_B', 'graph_gat_rand'), RK('csi800', 'results_B800', 'graph_gat') - RK('csi800', 'results_B800', 'graph_gat_rand')
    chk('#37', '两池合并 32 个 均值', np.r_[a3_, a8_].mean(), '+0.00250')
    chk('#37', '两池合并 32 个 t 检验 p（手算）', _t2(np.r_[a3_, a8_]), '7.6e-12')
    chk('#37', '两池效应差 Welch p', stats.ttest_ind(a3_, a8_, equal_var=False).pvalue, '0.96')

# ---------- #39 换打乱种子重新训练（独立重算：直接读结果文件）
with _sec('#39'):
    for U_, rb_, e_ in (('csi300', 'results_B', ('+0.00220', '16', '2.6e-05', '+0.00256', '16', '+0.00029', '0.0066')),
                        ('csi800', 'results_B800', ('+0.00256', '16', '7.3e-07', '+0.00256', '15', '-0.00005', '0.59'))):
        gr_ = RK(U_, rb_, 'graph_gat'); rs_ = 'results_S' + U_[3:]
        r1_, r2_, r42_ = RK(U_, rs_, 'graph_gat_rand1'), RK(U_, rs_, 'graph_gat_rand2'), RK(U_, rb_, 'graph_gat_rand')
        chk('#39', '%s 真−随(打乱种子1) 均值' % U_, (gr_ - r1_).mean(), e_[0])
        chk('#39', '%s 真−随(打乱种子1) 更优个数' % U_, ((gr_ - r1_) > 0).sum(), e_[1])
        chk('#39', '%s 真−随(打乱种子1) t 检验 p（手算）' % U_, _t2(gr_ - r1_), e_[2])
        chk('#39', '%s 真−随(打乱种子2) 均值' % U_, (gr_ - r2_).mean(), e_[3])
        chk('#39', '%s 真−随(打乱种子2) 更优个数' % U_, ((gr_ - r2_) > 0).sum(), e_[4])
        chk('#39', '%s 随1−随42 均值' % U_, (r1_ - r42_).mean(), e_[5])
        chk('#39', '%s 随1−随42 t 检验 p（手算）' % U_, _t2(r1_ - r42_), e_[6])
        chk('#39', '%s 三个随机图在同一种子上的 SD 平均' % U_, np.vstack([r42_, r1_, r2_]).std(axis=0, ddof=1).mean(),
            '0.00030' if U_ == 'csi300' else '0.00018')

# ---------- #40 共享初始化（独立重算：直接读结果文件，t 检验手算）
with _sec('#40'):
    for U_, e_ in (('csi300', ('+0.00251', '16', '8.5e-08', '0.00104', '0.974', '-0.00022', '4')),
                   ('csi800', ('+0.00273', '16', '4.5e-09', '0.00091', '0.983', '-0.00009', '4'))):
        si_ = RK(U_, 'results_SI' + U_[3:], 'graph_gat_si'); rsi_ = RK(U_, 'results_SI' + U_[3:], 'graph_gat_rand_si')
        bs_ = RK(U_, 'results_' + U_, 'base'); d_ = si_ - bs_
        chk('#40', '%s 真实图_si−MASTER 均值' % U_, d_.mean(), e_[0])
        chk('#40', '%s 真实图_si−MASTER 更优个数' % U_, (d_ > 0).sum(), e_[1])
        chk('#40', '%s 真实图_si−MASTER t 检验 p（手算）' % U_, _t2(d_), e_[2])
        chk('#40', '%s 真实图_si−MASTER 差值 SD' % U_, d_.std(ddof=1), e_[3])
        chk('#40', '%s 真实图_si vs MASTER 同种子相关' % U_, np.corrcoef(si_, bs_)[0, 1], e_[4])
        chk('#40', '%s 随机图_si−MASTER 均值' % U_, (rsi_ - bs_).mean(), e_[5])
        chk('#40', '%s 真实图_si−MASTER 按实测效应所需种子' % U_, n_exact(d_.std(ddof=1), d_.mean()), e_[6])

# ---------- #41 共享初始化的集成与回测（独立重算：pandas spearman / nlargest，ens_si.py 用 numpy 手写）
with _sec('#41'):
    for U_, suf_, e_ in (('csi300', '', ('0.08065', '+0.00336', '23.64', '+2.44')),       # 回测两项按 #46 修正口径
                         ('csi800', '_csi800', ('0.06991', '+0.00322', '27.78', '+2.67'))):
        zo_ = np.load('ens_compare%s_preds.npz' % suf_); zn_ = np.load('ens_si%s_preds.npz' % suf_)
        lab_, cut_ = zo_['labels'].astype(np.float64), zo_['cut']; _npz_win(zo_); _npz_win(zn_)   # 2026-10-10：标签转 float64（回测均值 float64 累加；秩不变）
        assert np.array_equal(cut_, zn_['cut']) and np.array_equal(np.nan_to_num(lab_), np.nan_to_num(zn_['labels']))
        dys_ = list(zip(cut_[:-1], cut_[1:]))
        ric_ = lambda pr: float(np.mean([pd.Series(pr[a:b]).corr(pd.Series(lab_[a:b]), method='spearman') for a, b in dys_]))
        _f64 = lambda P: P.mean(0, dtype=np.float64)   # 2026-10-10：集成均值显式 float64 累加
        chk('#41', '%s k=16 集成 真实图_si' % U_, ric_(_f64(zn_['real_si'])), e_[0])
        chk('#41', '%s k=16 真实图_si−MASTER' % U_, ric_(_f64(zn_['real_si'])) - ric_(_f64(zo_['base'])), e_[1])
        pick_ = list(zip(cut_[:-1], cut_[1:]))[::5]
        def ann2_(pr):
            rs_ = []
            for a, b in pick_:   # 同上：先选后看收益，缺失按当日均值计
                df_ = pd.DataFrame({'p': pr[a:b], 'y': lab_[a:b]})
                mu_ = df_.y.mean()
                rs_.append(df_.nlargest(30, 'p').y.fillna(mu_).mean() - mu_)
            return float((np.prod(1 + np.asarray(rs_)) ** (252 / 5 / len(rs_)) - 1) * 100)
        si_bt_ = np.array([ann2_(zn_['real_si'][s_]) for s_ in range(16)])
        bs_bt_ = np.array([ann2_(zo_['base'][s_]) for s_ in range(16)])
        chk('#41', '%s 回测 真实图_si 年化超额%%' % U_, si_bt_.mean(), e_[2])
        chk('#41', '%s 回测 真实图_si−MASTER pp' % U_, (si_bt_ - bs_bt_).mean(), e_[3])

# ---------- #42 #43 稳健性、成本、校正、参数量（独立重算：不调用 paper_robust.py / review_fix.py）
import pickle as _pk
with _sec('#42'):
    for U_, suf_, e42_ in (('csi300', '', ('74.7', '12.42', '2.44', '-0.00230', '0.00795')),   # 回测按 #46 修正口径
                           ('csi800', '_csi800', ('84.5', '14.92', '2.67', '-0.00320', '0.00565'))):
        z1_, z2_ = np.load('ens_compare%s_preds.npz' % suf_), np.load('ens_si%s_preds.npz' % suf_)
        lab_, cut_ = z1_['labels'].astype(np.float64), z1_['cut']   # 2026-10-10：float32 标签转 float64，回测均值按 float64 累加（秩不变）
        dys_ = list(zip(cut_[:-1], cut_[1:]))
        # 2026-10-10：z2_（ens_si）与 z1_（ens_compare）必须逐日逐股对齐：cut、标签相同；镜像 npz 另核股票代码与日期。
        # 此前只靠 #41 的断言，#41 缺文件时会被跳过。
        assert np.array_equal(z2_['cut'], cut_) and np.array_equal(z2_['labels'], z1_['labels'], equal_nan=True), '#42：ens_si 与 ens_compare 的 cut/标签不一致'
        assert ('inst' in z1_.files) == ('inst' in z2_.files) == ('dates' in z1_.files) == ('dates' in z2_.files)
        if 'inst' in z1_.files:
            assert np.array_equal(z2_['inst'], z1_['inst']) and np.array_equal(z2_['dates'], z1_['dates']), '#42：ens_si 与 ens_compare 的股票代码/日期不一致'
        if 'inst' in z1_.files:   # 2026-10-10：w611 镜像的 npz 已切到窗口（cut 从 0 重新起算），日期与股票代码随 npz 给出，
            ins_ = np.asarray(z1_['inst']); ddt_ = pd.DatetimeIndex(pd.to_datetime(z1_['dates']))   # 完整测试集 pickle 的索引对不上位
        else:                     # 原始 619 天 npz：照旧从测试集 pickle 取
            ix_ = _pk.load(open('data/opensource/%s_dl_test.pkl' % U_, 'rb')).get_index()
            dt_ = pd.DatetimeIndex(pd.to_datetime(np.asarray(ix_.get_level_values('datetime'))))
            ins_ = np.asarray(ix_.get_level_values('instrument'))
            ddt_ = pd.DatetimeIndex([dt_[a] for a, _ in dys_])
        assert len(ins_) == len(lab_) and len(ddt_) == N_DAYS and str(ddt_[0].date()) == D0, (len(ins_), len(lab_), len(ddt_), ddt_[0])
        _npz_win(z1_); _npz_win(z2_)
        pick_ = dys_[::5]
        def bt_(pr):   # 回测：pandas 选股，换手率用持仓集合
            ex_, tv_, prev_ = [], [], None
            for a, b in pick_:   # 同上：先选后看收益，缺失按当日均值计
                df_ = pd.DataFrame({'p': pr[a:b], 'y': lab_[a:b], 'i': ins_[a:b]})
                mu_ = df_.y.mean()
                top_ = df_.nlargest(30, 'p')
                ex_.append(top_.y.fillna(mu_).mean() - mu_)
                cur_ = set(top_.i); tv_.append(1.0 if prev_ is None else len(cur_ - prev_) / 30); prev_ = cur_
            ex_ = np.asarray(ex_); tv_ = np.asarray(tv_)
            ann_ = lambda v: float(np.prod(1 + v) ** (50.4 / len(v)) - 1)
            return ann_(ex_), float(np.mean(tv_[1:])), ann_(ex_ - 2 * 10e-4 * tv_)
        a0_, t0_, n0_ = np.mean([bt_(z1_['base'][s])[0] for s in range(16)]), np.mean([bt_(z1_['base'][s])[1] for s in range(16)]), np.mean([bt_(z1_['base'][s])[2] for s in range(16)])
        chk('#42', '%s 换手率（单边，%%）' % U_, 100 * t0_, e42_[0])
        chk('#42', '%s MASTER 净超额 10bp（%%）' % U_, 100 * n0_, e42_[1])
        si_bt_ = np.array([bt_(z2_['real_si'][s])[0] for s in range(16)])
        bs_bt_ = np.array([bt_(z1_['base'][s])[0] for s in range(16)])
        chk('#42', '%s 真实图_si−MASTER 年化差 pp' % U_, 100 * (si_bt_ - bs_bt_).mean(), e42_[2])
        LRq_ = [(lambda y: (~np.isnan(y), stats.rankdata(y[~np.isnan(y)])))(lab_[a:b]) for a, b in dys_]
        dr_ = lambda p: np.array([np.corrcoef(stats.rankdata(p[a:b][v]), ly)[0, 1] for (a, b), (v, ly) in zip(dys_, LRq_)])
        Db_ = np.array([dr_(z1_['base'][s]) for s in range(16)]); Ds_ = np.array([dr_(z2_['real_si'][s]) for s in range(16)])
        # 2026-10-10：窗口核验——两个 npz 的逐种子逐日 RankIC 在窗口上的均值，须等于 cwd 结果文件（MASTER 基线、results_SI 真实图_si）
        assert np.abs(Db_.mean(1) - M[U_]['base'].values).max() < _WIN_TOL and \
            np.abs(Ds_.mean(1) - RK(U_, 'results_SI' + U_[3:], 'graph_gat_si')).max() < _WIN_TOL, '#42：npz 与结果文件不同窗口'
        for y_, exp_ in ((2021 if U_ == 'csi300' else 2020, e42_[3]), (2022, e42_[4])):
            sel_ = np.flatnonzero(ddt_.year == y_)
            chk('#42', '%s %d 年 真实图_si−MASTER RankIC 差' % (U_, y_), (Ds_[:, sel_].mean(1) - Db_[:, sel_].mean(1)).mean(), exp_)

with _sec('#43'):
    Dp_ = pd.read_csv('D_pairs.csv')
    # 2026-10-10：窗口核验——D_pairs.csv 由 analyze_D.py 产出。逐行用 cwd 的 daily_ic 在本进程重算 diff、p_t、p_dm 并断言相等，
    # 证明它与当前窗口同源（过时的 619 天副本留在 w611/ 里会在这里报错，而不是悄悄对上 619 天台账）。
    _dpk = {(r.universe, r.metric, r.tag, int(r.a), int(r.b)): (r.diff, r.p_t, r.p_dm) for r in Dp_.itertuples(index=False)}
    assert len(Dp_) == len(_dpk) == 2 * 2 * len(T7) * 120, ('D_pairs.csv 行数', len(Dp_))
    for U_ in ('csi300', 'csi800'):
        for t_ in T7:
            df_ = pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U_, t_))
            for met_ in ('IC', 'RIC'):
                S_ = {s: df_[df_.seed == s][met_].values for s in range(16)}
                assert all(len(v) == N_DAYS for v in S_.values())
                for a_, b_ in itertools.combinations(range(16), 2):
                    d_ = S_[a_] - S_[b_]; f_ = _dpk[(U_, met_, t_, a_, b_)]
                    assert abs(d_.mean() - f_[0]) < 1e-12 and abs(stats.ttest_1samp(d_, 0).pvalue - f_[1]) < 1e-9 and abs(dm_p(d_) - f_[2]) < 1e-9, \
                        ('#43：D_pairs.csv 与 cwd 的 daily_ic 不同窗口', U_, met_, t_, a_, b_)
    for U_, met_, col_, exp_ in (('csi300', 'RIC', 'p_t', '31.5'), ('csi800', 'RIC', 'p_t', '41.3'),
                                 ('csi300', 'RIC', 'p_dm', '9.0'), ('csi800', 'RIC', 'p_dm', '15.8')):
        g_ = Dp_[(Dp_.universe == U_) & (Dp_.metric == met_)]
        chk('#43', '%s %s %s 误判率（%%）' % (U_, met_, col_), 100 * (g_[col_] < 0.05).mean(), exp_)
        chk('#43', '%s %s 比较对数' % (U_, met_), len(g_), '840')

def _holm(ps_):
    o_ = np.argsort(ps_); adj_ = np.empty(len(ps_)); run_ = 0.0
    for i_, k_ in enumerate(o_):
        run_ = max(run_, (len(ps_) - i_) * ps_[k_]); adj_[k_] = min(run_, 1.0)
    return adj_
_rk = lambda U_, d_, t_: np.array([float(pd.read_csv('%s/%s/%s_%d.csv' % (BS, d_, t_, s)).RankIC.iloc[0]) for s in range(16)])
with _sec('#43'):
    _ps = []
    for U_, rb_ in (('csi300', 'results_B'), ('csi800', 'results_B800')):
        g_, r_, b_ = _rk(U_, rb_, 'graph_gat'), _rk(U_, rb_, 'graph_gat_rand'), _rk(U_, 'results_' + U_, 'base')
        si_, rsi_ = _rk(U_, 'results_SI' + U_[3:], 'graph_gat_si'), _rk(U_, 'results_SI' + U_[3:], 'graph_gat_rand_si')
        _ps += [stats.ttest_1samp(g_ - r_, 0).pvalue, stats.ttest_1samp(si_ - b_, 0).pvalue, stats.ttest_1samp(rsi_ - b_, 0).pvalue]
    _h = _holm(np.array(_ps))
    chk('#43', 'Holm 后 CSI300 真实图−打乱图 p', _h[0], '2.0e-05')
    chk('#43', 'Holm 后 CSI300 真实图_si−MASTER p', _h[1], '4.3e-07')
    chk('#43', 'Holm 后 CSI800 真实图_si−MASTER p', _h[4], '2.7e-08')
    chk('#43', 'RankIC 家族 Holm 后显著个数', (_h < 0.05).sum(), '4')

# ---------- #44 纯容量模块（独立重算：直接读结果文件，t 检验手算）
with _sec('#44'):
    _ffn_si = _rk('csi300', 'results_E300', 'base_ffn_si'); _ffn = _rk('csi300', 'results_E300', 'base_ffn')
    _b300 = _rk('csi300', 'results_csi300', 'base')
    chk('#44', '纯容量_si−MASTER 均值', (_ffn_si - _b300).mean(), '+0.00019')
    chk('#44', '纯容量_si−MASTER 差值 SD', (_ffn_si - _b300).std(ddof=1), '0.00062')
    chk('#44', '纯容量_si−MASTER t 检验 p（手算）', _t2(_ffn_si - _b300), '0.23')
    chk('#44', '纯容量_si vs MASTER 同种子相关', np.corrcoef(_ffn_si, _b300)[0, 1], '0.992')
    chk('#44', '纯容量−MASTER 差值 SD（不对齐）', (_ffn - _b300).std(ddof=1), '0.00665')
    chk('#44', '纯容量 vs MASTER 同种子相关（不对齐）', np.corrcoef(_ffn, _b300)[0, 1], '-0.074')

# ---------- #45 纯容量模块 CSI800（独立重算）
with _sec('#45'):
    _f8s = _rk('csi800', 'results_E800', 'base_ffn_si'); _f8 = _rk('csi800', 'results_E800', 'base_ffn'); _b800 = _rk('csi800', 'results_csi800', 'base')
    chk('#45', 'CSI800 纯容量_si−MASTER 均值', (_f8s - _b800).mean(), '-0.00018')
    chk('#45', 'CSI800 纯容量_si−MASTER 差值 SD', (_f8s - _b800).std(ddof=1), '0.00062')
    chk('#45', 'CSI800 纯容量_si−MASTER t 检验 p（手算）', _t2(_f8s - _b800), '0.27')
    chk('#45', 'CSI800 纯容量_si vs MASTER 同种子相关', np.corrcoef(_f8s, _b800)[0, 1], '0.993')
    chk('#45', 'CSI800 纯容量−MASTER 差值 SD（不对齐）', (_f8 - _b800).std(ddof=1), '0.00533')
    chk('#45', 'CSI800 纯容量 vs MASTER 同种子相关（不对齐）', np.corrcoef(_f8, _b800)[0, 1], '0.533')

# ---------- #49 行业指示分支、固定随机分组（独立重算：直接读结果文件）
with _sec('#49'):
    for _U, _e in (('csi300', dict(ind='-0.00157', ind_sd='0.00034', ind_pos='0', gi='+0.00408', fx='+0.00011', fx_sd='0.00061', fx_p='0.48', gf='+0.00240', fr='+0.00033', fr_p='0.0066')),
                   ('csi800', dict(ind='-0.00069', ind_sd='0.00036', ind_pos='0', gi='+0.00342', fx='-0.00018', fx_sd='0.00053', fx_p='0.19', gf='+0.00291', fr='-0.00009', fr_p='0.27'))):
        _X = 'results_X' + _U[3:]; _SI = 'results_SI' + _U[3:]
        _bx = _rk(_U, 'results_' + _U, 'base'); _ind = _rk(_U, _X, 'base_ind_si'); _fx = _rk(_U, _X, 'graph_gat_fixed_si')
        _gs = _rk(_U, _SI, 'graph_gat_si'); _rs = _rk(_U, _SI, 'graph_gat_rand_si')
        chk('#49', _U + ' 行业指示_si−MASTER 均值', (_ind - _bx).mean(), _e['ind'])
        chk('#49', _U + ' 行业指示_si−MASTER 差值 SD', (_ind - _bx).std(ddof=1), _e['ind_sd'])
        chk('#49', _U + ' 行业指示_si−MASTER 为正个数', int(((_ind - _bx) > 0).sum()), _e['ind_pos'])
        chk('#49', _U + ' 真实图_si−行业指示_si 均值', (_gs - _ind).mean(), _e['gi'])
        chk('#49', _U + ' 固定分组_si−MASTER 均值', (_fx - _bx).mean(), _e['fx'])
        chk('#49', _U + ' 固定分组_si−MASTER 差值 SD', (_fx - _bx).std(ddof=1), _e['fx_sd'])
        chk('#49', _U + ' 固定分组_si−MASTER t 检验 p（手算）', _t2(_fx - _bx), _e['fx_p'])
        chk('#49', _U + ' 真实图_si−固定分组_si 均值', (_gs - _fx).mean(), _e['gf'])
        chk('#49', _U + ' 固定分组_si−打乱图_si 均值', (_fx - _rs).mean(), _e['fr'])
        chk('#49', _U + ' 固定分组_si−打乱图_si t 检验 p（手算）', _t2(_fx - _rs), _e['fr_p'])

# ---------- #51 行业内去均值输入（独立重算：直接读结果文件）
with _sec('#51'):
    for _U, _e in (('csi300', ('-0.02808', '0.00490', '0.082', '+0.03059')), ('csi800', ('-0.01266', '0.00417', '0.730', '+0.01539'))):
        _bx = _rk(_U, 'results_' + _U, 'base'); _dm = _rk(_U, 'results_D' + _U[3:], 'base_dm'); _gs = _rk(_U, 'results_SI' + _U[3:], 'graph_gat_si')
        chk('#51', _U + ' 去均值−MASTER 均值', (_dm - _bx).mean(), _e[0])
        chk('#51', _U + ' 去均值−MASTER 差值 SD', (_dm - _bx).std(ddof=1), _e[1])
        chk('#51', _U + ' 去均值−MASTER 为正个数', int(((_dm - _bx) > 0).sum()), '0')
        chk('#51', _U + ' 去均值 vs MASTER 同种子相关', np.corrcoef(_dm, _bx)[0, 1], _e[2])
        chk('#51', _U + ' 真实图_si−去均值 均值', (_gs - _dm).mean(), _e[3])

# ---------- #50 逐日检验的真实水平（独立重算：对 csi800 RIC 的 840 对重做 L=10 分块自助，B=999，固定种子；其余读结果文件核对）
with _sec('#50'):
    _bs = pd.read_csv('analyze_bootstrap_rates.csv')
    # 2026-10-10：窗口核验——该文件由 analyze_bootstrap.py 产出。其 dm_reject（名义 DM-HAC lag 5 的 5% 拒绝率，与自助无关、确定性）
    # 用 cwd 的 daily_ic 在本进程逐格重算（两池 × IC/RIC，L=10/20 两行），断言对数为 840、拒绝对数相等。
    assert len(_bs) == 8 and set(_bs.L) == {10, 20}, ('analyze_bootstrap_rates.csv 行', len(_bs))
    for U_ in ('csi300', 'csi800'):
        _D = {t_: pd.read_csv('%s/daily_ic/%s_%s.csv' % (BS, U_, t_)) for t_ in T7}
        for met_ in ('IC', 'RIC'):
            _np = _nr = 0
            for t_ in T7:
                S_ = {s: _D[t_][_D[t_].seed == s][met_].values for s in range(16)}
                assert all(len(v) == N_DAYS for v in S_.values())
                for a_, b_ in itertools.combinations(range(16), 2): _np += 1; _nr += dm_p(S_[a_] - S_[b_]) < .05
            g_ = _bs[(_bs.universe == U_) & (_bs.metric == met_)]
            assert len(g_) == 2 and (g_.n_pairs == _np).all() and (np.round(g_.dm_reject * _np).astype(int) == _nr).all(), \
                ('#50：analyze_bootstrap_rates.csv 与 cwd 的 daily_ic 不同窗口', U_, met_, _nr, list(g_.dm_reject * _np))
    _bs = _bs[_bs.L == 10].set_index(['universe', 'metric'])
    chk('#50', 'csi300 RIC DM 真实水平（结果文件）', _bs.loc[('csi300', 'RIC'), 'dm_true_size'], '0.069')
    chk('#50', 'csi800 RIC 自助校准后拒绝率（结果文件）', _bs.loc[('csi800', 'RIC'), 'boot_reject'], '0.131')
def _hac_z(D, lag=5):
    D = np.atleast_2d(np.asarray(D, float)); n = D.shape[1]; E = D - D.mean(1, keepdims=True); v = (E * E).sum(1) / n
    for l in range(1, lag + 1): v = v + 2 * (1 - l / (lag + 1)) * (E[:, l:] * E[:, :-l]).sum(1) / n
    return D.mean(1) / np.sqrt(v / n)
with _sec('#50'):
    _rng = np.random.default_rng(7); _n = N_DAYS; _L = 10; _B = 999   # 2026-10-10：619 改为输入窗口天数
    _starts = _rng.integers(0, _n, size=(_B, int(np.ceil(_n / _L)))); _idx = ((_starts[:, :, None] + np.arange(_L)) % _n).reshape(_B, -1)[:, :_n]
    _dd = {t: pd.read_csv('backup_server/daily_ic/csi800_%s.csv' % t) for t in ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']}
    _rej = 0; _tot = 0
    import itertools as _it
    for _t, _df in _dd.items():
        _S = {s: _df[_df.seed == s].RIC.values for s in range(16)}
        assert all(len(v) == _n for v in _S.values())   # 2026-10-10：逐日序列长度必须等于窗口天数
        for _a, _b in _it.combinations(range(16), 2):
            _d = _S[_a] - _S[_b]; _z = float(_hac_z(_d)[0]); _e = _d - _d.mean(); _zb = _hac_z(_e[_idx])
            _rej += ((np.sum(np.abs(_zb) >= abs(_z)) + 1) / (_B + 1) < 0.05); _tot += 1
    chk_range('#50', 'csi800 RIC 自助校准后拒绝率（另一随机种子重算）', _rej / _tot, 0.11, 0.15, '0.131')

# ---------- 汇总
R = pd.DataFrame(OUT, columns=['台账', '项目', '台账值', '重算值', '状态']); R.to_csv('verify_report.csv', index=False, encoding='utf-8-sig')
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(R.to_string(index=False))
print('\n功效表：近似法（台账） vs 精确非中心 t 法（最少 / 中位 / 最多）')
for (U, dd), v in EXACT.items(): print('  %s Δ=%.3f 精确 %s' % (U, dd, v))
bad = R[R.状态 == '**不一致**']
miss = R[R.状态 == '缺少文件']
# 2026-10-10：「共核对」行（repro_check.py 解析的那一行）末尾加计缺少文件数；前半段格式不变，旧的「不一致 (\d+)」解析照常可用
print('\n共核对 %d 项：OK %d，不一致 %d，信息 %d，缺少文件 %d' % (len(R), (R.状态 == 'OK').sum(), len(bad), (R.状态 == '信息').sum(), len(miss)))
# 2026-10-10：单列不一致与缺少文件的行，并在最后一行分别计数
if len(bad) or len(miss):
    print('\n不一致 / 缺少文件 的行：'); print(pd.concat([bad, miss]).to_string(index=False))
print('\n汇总（窗口 %d 天，首日 %s）：OK %d，不一致 %d，缺少文件 %d，信息 %d，合计 %d' % (
    N_DAYS, D0, (R.状态 == 'OK').sum(), len(bad), len(miss), (R.状态 == '信息').sum(), len(R)), flush=True)
if len(miss):   # 2026-10-10（复核者意见）：缺少文件即失败，退出码 1——缺台账输入的运行不能被当作「通过」
    sys.exit('verify_all.py：%d 行缺少文件，退出码 1' % len(miss))
