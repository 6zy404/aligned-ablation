"""611 天镜像目录 w611/（2026-10-10，第三份审阅意见 05）。
在 w611/ 下按原相对路径重建分析脚本读取的输入，只保留发布方测试段 2020-07-01..2022-12-30（611 天）：
  - backup_server/results_*/{tag}_{seed}.csv、results_seedchk/：IC / ICIR / RankIC / RankICIR 用 611 天逐日值重算
    （MASTER 系列与 GRU 来自 preds/ 统一预测库，基线编码器来自 backup_server/daily_ic）；其余列照抄。
    ICIR = 均值 / 总体标准差（ddof=0），与 SequenceModel.predict 相同。
    results_B/base_swa_* 不进镜像：SWA 平均权重当时没有保存，611 天上无法重算，SWA 案例仍按 619 天报告。
  - backup_server/results_*/*.log 照抄（与窗口无关）。
  - backup_server/daily_ic/*.csv：去掉 2020-07-01 之前的 8 天，day 从 0 重新编号。
  - ens_compare{,_csi800}_preds.npz、ens_si{,_csi800}_preds.npz：由 preds/ 重新生成并截到 611 天（cut 重新起算）；
    生成前先核对 619 天版本与原文件逐元素一致。
然后在 w611/ 里运行原脚本：cd w611 && python ../xxx.py。
用法: python build_w611.py"""
import csv, glob, os, shutil
import numpy as np, pandas as pd

START = '2020-07-01'
W = 'w611'
BS = 'backup_server'
SKIP_DIRS = {'results_Bpre', 'results_Fpre', 'results_F_invalid_未传order_seed'}   # 预跑 / 作废，不进镜像
_daily = {}


def daily(U, tag):
    """逐种子逐日 IC/RIC（619 天），一律来自 preds/（本机推理），保证所有 611 天数字同一来源。"""
    k = (U, tag)
    if k not in _daily:
        p = 'preds/%s_%s_daily.csv' % (U, tag)
        d = pd.read_csv(p)
        assert d.groupby('seed').size().eq(619).all(), (p, d.groupby('seed').size().unique())
        _daily[k] = d
    return _daily[k]


def metrics(d):
    d = d[d.date >= START]
    assert len(d) == 611, len(d)
    ic, ric = d.IC.values, d.RIC.values
    return dict(IC=ic.mean(), ICIR=ic.mean() / ic.std(), RankIC=ric.mean(), RankICIR=ric.mean() / ric.std())


def mirror_results(src, U, tag_of):
    """src：结果目录；tag_of：文件名 -> (tag, seed)。返回 (文件数, 619 天重算与记录的最大差)。"""
    dst = os.path.join(W, src)
    os.makedirs(dst, exist_ok=True)
    n, mx = 0, 0.0
    for f in sorted(os.listdir(src)):
        sp = os.path.join(src, f)
        if f.startswith('base_swa'):           # SWA 只存在于 619 天口径（平均权重未保存），镜像里不放，用到的脚本直接读原目录
            continue
        if f.endswith('.log') or not f.endswith('.csv'):
            shutil.copy2(sp, os.path.join(dst, f)); continue
        tag, seed = tag_of(f)
        rows = list(csv.DictReader(open(sp, encoding='utf-8')))
        assert len(rows) == 1, sp
        r = rows[0]
        dt = tag if tag != 'base_swa' else 'base'
        d = daily(U, dt)
        d = d[d.seed == seed]
        assert len(d) == 619, (sp, len(d))
        mx = max(mx, abs(d.RIC.mean() - float(r['RankIC'])))
        r.update({k: repr(float(v)) for k, v in metrics(d).items()})
        if tag == 'base_swa':
            r['swa_IC'] = r['swa_RankIC'] = ''
        with open(os.path.join(dst, f), 'w', encoding='utf-8', newline='') as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerow(r)
        n += 1
    return n, mx


def split_name(f):
    stem = f[:-4]
    tag, seed = stem.rsplit('_', 1)
    return tag, int(seed)


if __name__ == '__main__':
    os.makedirs(W, exist_ok=True)
    # 1) 结果文件
    for src in sorted(glob.glob('%s/results_*' % BS)) + ['results_seedchk']:
        if os.path.basename(src) in SKIP_DIRS:
            continue
        b = os.path.basename(src)
        U = 'csi800' if (b.endswith('800') or b == 'results_csi800') else 'csi300'
        n, mx = mirror_results(src, U, split_name)
        print('%-32s %3d 个结果文件  619 天逐日均值与记录最大差 %.1e' % (src, n, mx), flush=True)
    # 2) 逐日 IC：由 preds/ 生成（格式同 backup_server/daily_ic），并核对与服务器版 daily_ic 的差
    os.makedirs(os.path.join(W, BS, 'daily_ic'), exist_ok=True)
    for p in sorted(glob.glob('%s/daily_ic/*.csv' % BS)):
        U, tag = os.path.basename(p)[:-4].split('_', 1)
        srv = pd.read_csv(p)
        d = daily(U, tag)[['tag', 'seed', 'day', 'date', 'IC', 'RIC']].copy()
        d['tag'] = srv.tag.iloc[0]
        assert (d.date.values == srv.date.values).all() and (d.seed.values == srv.seed.values).all(), p
        dmax = float(np.abs(d.RIC.values - srv.RIC.values).max())
        d = d[d.date >= START].copy()
        d['day'] = d.groupby('seed').cumcount()
        assert d.groupby('seed').size().eq(611).all(), p
        d.to_csv(os.path.join(W, p), index=False)
        print('daily_ic %-28s 本机与服务器逐日 RankIC 最大差 %.1e，已截到 611 天' % (os.path.basename(p), dmax), flush=True)
    # 4) 与窗口无关的原始输入（白名单；分析脚本的输出一律不拷，避免 619 天的旧输出混进来）
    for f in ('model/performance.xlsx', 'seedchk_seeds.txt', 'industry_raw.csv'):
        os.makedirs(os.path.join(W, os.path.dirname(f)) if os.path.dirname(f) else W, exist_ok=True)
        shutil.copy2(f, os.path.join(W, f))
    os.makedirs(os.path.join(W, 'paper'), exist_ok=True)
    os.makedirs(os.path.join(W, 'paper_zh'), exist_ok=True)
    shutil.copy2('paper/table_seeds.tex', os.path.join(W, 'paper', 'table_seeds.tex'))
    # 3) 集成用预测矩阵
    for U, sfx in (('csi300', ''), ('csi800', '_csi800')):
        for fn, keys in (('ens_compare%s_preds.npz' % sfx, {'base': 'base', 'real': 'graph_gat', 'rand': 'graph_gat_rand'}),
                         ('ens_si%s_preds.npz' % sfx, {'real_si': 'graph_gat_si', 'rand_si': 'graph_gat_rand_si'})):
            old = np.load(fn)
            new = {}
            for k, tag in keys.items():
                z = np.load('preds/%s_%s.npz' % (U, tag))
                assert np.array_equal(z['cut'], old['cut']), (fn, k)
                assert np.allclose(z['labels'], old['labels'], equal_nan=True), (fn, k)
                dmax = float(np.nanmax(np.abs(z['preds'].astype(np.float64) - old[k])))
                print('%s %-8s 619 天预测与原文件最大差 %.1e' % (fn, k, dmax), flush=True)
                assert dmax < 1e-4, (fn, k, dmax)
                new[k] = old[k]                       # 用原文件的数值，只截窗口
                dates, inst = z['dates'], z['inst']
            i0 = int(np.searchsorted(dates, START))
            assert dates[i0] == START and i0 == 8, (i0, dates[i0])
            cut = old['cut']
            a = cut[i0]
            out = {k: v[:, a:] for k, v in new.items()}
            # 新增 dates（611 个交易日）与 inst（逐行股票代码），下游不必再读 dl_test.pkl 的索引
            np.savez_compressed(os.path.join(W, fn), labels=old['labels'][a:], cut=cut[i0:] - a,
                                dates=dates[i0:], inst=inst[a:], **out)
            print('%s -> w611，%d 天，%d 行' % (fn, len(cut) - 1 - i0, len(old['labels']) - a), flush=True)
