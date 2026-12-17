"""第三份审阅意见 08 (i)：特征与标签的时间对齐检查（2026-10-10）。
标签打乱的负对照查不出特征本身的前视，这里直接查日期：若 t 日特征只用到 t 日及以前的信息、标签为
c_{t+5}/c_{t+1}−1，则 t 日标签与 t+k 日因子的截面秩相关在 k≤1 时只有普通因子 IC 的量级，k≥2（因子窗口开始覆盖
标签窗口）时才跳高。
移植自 内部复核记录（158 个个股因子 × 滞后）与 p08v2_timing.py（63 个市场特征）。
输入（只读）：data/opensource/{csi300,csi800}_dl_test.pkl 的 data_arr / data_index。列 0..157 为 Alpha158 个股因子
（列 0 = KMID，列 13 = ROC5，按 Alpha158 顺序：9 个 K 线 + 4 个价格 + ROC5 起），列 158..220 为 63 个市场特征
（同日各股相同），最后一列为标签。
做法：(a) 每个因子 j、滞后 k∈{−5,−1,0,1,2,5,6}：逐日在标签与因子都非 NaN 的股票上算 Spearman（≥30 只才计），
      再对日平均；报告每个 k 上 158 个因子 |ρ| 的最大值及对应因子，ROC5（列 13）和 KMID（列 0）在各 k 上的值。
      t 与 t+k 都必须落在窗口内（先把面板截到窗口，再错位）。
    (b) 市场特征：逐日取值（核对同日各股相同），与当日 / 次日个股 KMID 截面均值的跨日 Pearson 相关，报告 63 列中
      |r| 的最大值及对应列；另给 k=−2..2 全表和与 ROC5 截面均值的对照。
窗口：主口径 611 天（2020-07-01..2022-12-30，先截面板）；619 天单独成块对照（复现 p08 的旧输出）。
输出：r3_out/timing_output.txt；r3_out/timing_factor_lags.csv（股票池、窗口、因子、k、平均秩相关、计入天数）。
用法：在 MASTER/ 下 python r3_timing.py [csi300,csi800]"""
import os, pickle, sys
import numpy as np, pandas as pd

START = '2020-07-01'
OUT = 'r3_out'
LAGS = [-5, -1, 0, 1, 2, 5, 6]
KMID, ROC5 = 0, 13
UNIS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['csi300', 'csi800']
os.makedirs(OUT, exist_ok=True)
LOG = []


def say(s=''):
    print(s, flush=True)
    LOG.append(s)


def mean_rowcorr(a, b):
    """a, b：(T', N) 已错位对齐的面板。逐行在共同非 NaN 的股票上取秩（平均秩）算 Pearson，≥30 只且秩非常数才计，返回均值与天数。
    与 p08_timing.mean_rowcorr 逐行循环等价，这里向量化。"""
    ok = ~(np.isnan(a) | np.isnan(b))
    ra = pd.DataFrame(np.where(ok, a, np.nan)).rank(axis=1).values
    rb = pd.DataFrame(np.where(ok, b, np.nan)).rank(axis=1).values
    n = ok.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        ca = ra - np.nanmean(ra, 1, keepdims=True)
        cb = rb - np.nanmean(rb, 1, keepdims=True)
        num = np.nansum(ca * cb, 1)
        den = np.sqrt(np.nansum(ca * ca, 1) * np.nansum(cb * cb, 1))
        good = (n >= 30) & (den > 0)
        r = num[good] / den[good]
    return (r.mean() if len(r) else np.nan), int(good.sum())


def lagpair(lab, f, k):
    T = lab.shape[0]
    if k >= 0:
        return lab[:T - k], f[k:]
    return lab[-k:], f[:T + k]


ROWS = []
SUMMARY = {}
for uni in UNIS:
    d = pickle.load(open('data/opensource/%s_dl_test.pkl' % uni, 'rb'))
    n = len(d.data_index)
    assert d.data_arr.shape[0] == n + 1 and np.isnan(d.data_arr[-1]).all()   # 末行为 TSDataSampler 的 NaN 填充行
    arr = d.data_arr[:n]
    assert arr.shape[1] == 222, arr.shape
    idx = d.data_index
    dates = idx.get_level_values('datetime')
    udates = pd.Index(sorted(dates.unique()))
    ds = udates.strftime('%Y-%m-%d')
    assert len(udates) == 619 and ds[0] == '2020-06-17' and ds[8] == START and ds[-1] == '2022-12-30', (len(udates), ds[0], ds[8])
    uinst = pd.Index(sorted(idx.get_level_values('instrument').unique()))
    ri = udates.get_indexer(dates); ci = uinst.get_indexer(idx.get_level_values('instrument'))
    T, N = len(udates), len(uinst)

    def panel(col):
        m = np.full((T, N), np.nan, dtype=np.float32)        # 原数据即 float32；秩不受影响，省内存
        m[ri, ci] = arr[:, col]
        return m

    lab_full = panel(arr.shape[1] - 1)
    feats = [panel(j) for j in range(158)]
    # 市场特征逐日值（核对同日各股相同）
    mk = pd.DataFrame(arr[:, 158:221]).assign(t=ri).groupby('t')
    sd_max = float(np.nanmax(mk.std().values))
    M_full = mk.mean().sort_index().values            # (619, 63)
    assert M_full.shape == (619, 63)
    kbar_full = np.nanmean(feats[KMID].astype(np.float64), 1)
    r5bar_full = np.nanmean(feats[ROC5].astype(np.float64), 1)
    say('#' * 100)
    say('%s test：%d 天、%d 只股票、%d 行；市场特征同日跨股票 SD 最大 %.1e' % (uni, T, N, n, sd_max))
    assert sd_max == 0.0, sd_max
    for wname, w0 in (('611', 8), ('619', 0)):
        lab = lab_full[w0:]
        Tw = lab.shape[0]
        assert Tw == (611 if wname == '611' else 619) and ds[w0] == (START if wname == '611' else '2020-06-17')
        R = np.full((158, len(LAGS)), np.nan); ND = np.zeros((158, len(LAGS)), int)
        for j in range(158):
            f = feats[j][w0:]
            for q, k in enumerate(LAGS):
                R[j, q], ND[j, q] = mean_rowcorr(*lagpair(lab, f, k))
                ROWS.append((uni, wname, j, k, R[j, q], ND[j, q]))
        say('=' * 100)
        say('%s 窗口 %s 天（%s..%s）：158 个个股因子，|mean daily Spearman(label_t, factor_{t+k})| 的最大值' % (uni, wname, ds[w0], ds[-1]))
        for q, k in enumerate(LAGS):
            a = np.abs(R[:, q]); j = int(np.nanargmax(a))
            say('  k=%+d  max|rho| = %.3f（因子 %d，rho %+.3f）  median|rho| = %.3f  计入天数 %d'
                % (k, a[j], j, R[j, q], np.nanmedian(a), ND[j, q]))
            SUMMARY[uni, wname, k] = (a[j], j, R[j, q])
        kle1 = [q for q, k in enumerate(LAGS) if k <= 1]
        a = np.abs(R[:, kle1]); jj, qq = np.unravel_index(np.nanargmax(a), a.shape)
        say('  k∈{-5,-1,0,1} 合并：max|rho| = %.3f（因子 %d，k=%+d）' % (a[jj, qq], jj, LAGS[kle1[qq]]))
        say('  ROC5（列 13）各 k：' + ' '.join('%+d:%+.3f' % (k, R[ROC5, q]) for q, k in enumerate(LAGS)))
        say('  KMID（列 0）各 k：' + ' '.join('%+d:%+.3f' % (k, R[KMID, q]) for q, k in enumerate(LAGS)))
        # (b) 市场特征
        M = M_full[w0:]; kbar = kbar_full[w0:]; r5bar = r5bar_full[w0:]
        say('  市场特征（63 列）与个股截面均值的跨日 Pearson 相关；k 表示「市场特征 t+k 日 对 截面均值 t 日」：')
        for nm, s in (('KMID 均值', kbar), ('ROC5 均值', r5bar)):
            for k in (-2, -1, 0, 1, 2):
                cs = []
                for c in range(63):
                    x = pd.Series(M[:, c]).shift(-k).values      # 市场特征 t+k 日
                    ok = ~(np.isnan(x) | np.isnan(s))
                    cs.append(np.corrcoef(x[ok], s[ok])[0, 1] if np.std(x[ok]) > 0 else np.nan)
                cs = np.array(cs); j = int(np.nanargmax(np.abs(cs)))
                tag = {0: '（同日）', -1: '（= 市场特征 t 日 对 次日 截面均值）', 1: '（= 市场特征 t 日 对 前一日 截面均值）'}.get(k, '')
                say('    vs %s k=%+d  max|r| = %.3f（列 %d，r %+.3f）%s' % (nm, k, abs(cs[j]), 158 + j, cs[j], tag))
                SUMMARY[uni, wname, 'mkt', nm, k] = (abs(cs[j]), 158 + j, cs[j])
    del feats, arr, d

say()
say('=' * 100)
say('汇总（611 天主口径 | 619 天对照）')
for uni in UNIS:
    for k in LAGS:
        a, b = SUMMARY[uni, '611', k], SUMMARY[uni, '619', k]
        say('  %s k=%+d  max|rho| 611: %.3f（因子 %d）| 619: %.3f（因子 %d）' % (uni, k, a[0], a[1], b[0], b[1]))
    for k, nm in ((0, '同日'), (-1, '次日')):
        a, b = SUMMARY[uni, '611', 'mkt', 'KMID 均值', k], SUMMARY[uni, '619', 'mkt', 'KMID 均值', k]
        say('  %s 市场特征 vs %s KMID 截面均值 max|r| 611: %.3f（列 %d）| 619: %.3f（列 %d）' % (uni, nm, a[0], a[1], b[0], b[1]))
pd.DataFrame(ROWS, columns=['universe', 'window', 'feature', 'k', 'mean_rank_corr', 'n_days']).to_csv(
    os.path.join(OUT, 'timing_factor_lags.csv' if len(UNIS) == 2 else 'timing_factor_lags_%s.csv' % '_'.join(UNIS)), index=False)
open(os.path.join(OUT, 'timing_output.txt' if len(UNIS) == 2 else 'timing_output_%s.txt' % '_'.join(UNIS)), 'w',
     encoding='utf-8').write('\n'.join(LOG) + '\n')
print('写出 r3_out/timing_output.txt、r3_out/timing_factor_lags.csv')
