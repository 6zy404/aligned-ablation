"""R16 analysis, exactly as pre-specified in ../预设方案_R16.md (v2). 2026-12-15. Reference copy: reads raw run outputs that are not shipped (paths relative to the project root).

Primary:   r_A(eta) = Pearson corr over seeds of final metric, aligned arm A vs baseline B.
           H1 (MASTER): r_A(1e-3) < r_A(1e-5);  H2 (ViT): r_A(1e-4) > r_A(1e-3) (both 5090 runs).
           Fisher z difference, two-sided z test, 95% interval on the z scale, Holm over {H1, H2}.
Secondary: r_A, r_P, VR = Var(P-B)/Var(A-B) with Pitman-Morgan 95% interval, arm means, per-epoch coupling curves.
Failure rule: a seed missing / non-finite is dropped (no replacement); fewer than 12 complete seeds -> "无法完成".
Metric: MASTER = mean RankIC over the 611 test days (2020-07-01..2022-12-30); ViT = test accuracy.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
M = 'MASTER'
R16 = 'R16'
B2 = 'vit_cifar10/results'
OUT = f'{R16}/analysis'
SEEDS = list(range(16))
START, END, N611 = '2020-07-01', '2022-12-30', 611
RT = dict(float_precision='round_trip')
MARMS = {'B': 'base', 'P': 'graph_gat', 'A': 'graph_gat_si'}
VARMS = {'B': 'base', 'P': 'plain', 'A': 'full'}
MDIRS = sorted(glob.glob(f'{M}/results_LR300_m*/results_LR300'))


# ---------------- loading ----------------
def master_paper(tag):
    d = pd.read_csv(f'{M}/preds/csi300_{tag}_daily.csv', **RT)
    d = d[(d.date >= START) & (d.date <= END)]
    g = d.groupby('seed')
    assert sorted(g.groups) == SEEDS and (g.size() == N611).all(), tag
    return g.RIC.mean().loc[SEEDS].values


PAPER619 = {'base': 'results_csi300/base_{}.csv', 'graph_gat': 'results_B/graph_gat_{}.csv',
            'graph_gat_si': 'results_SI300/graph_gat_si_{}.csv'}


def master_paper619(tag):
    """Sensitivity metric: 619-day RankIC recorded on the RTX 5090 server at the end of training (same source as R16)."""
    return np.array([float(pd.read_csv(f'{M}/backup_server/' + PAPER619[tag].format(s), **RT).RankIC.iloc[0]) for s in SEEDS])


def master_meta(tag, s):
    hits = [p for d in MDIRS for p in [f'{d}/{tag}_{s}_meta.json'] if os.path.isfile(p)]
    return [json.load(open(p, encoding='utf-8')) for p in hits]


def master_new(lr, key='ric611'):
    out = {}
    for k, arm in MARMS.items():
        v = []
        for s in SEEDS:
            ms = master_meta(f'{arm}_lr{lr}', s)
            assert len(ms) <= 1, ('duplicate run', arm, lr, s)
            ok = ms and np.isfinite(ms[0]['ric611']) and ms[0]['last_logged_equals_final'] and abs(ms[0]['lr'] - float(lr)) < 1e-15
            v.append(ms[0][key] if ok else np.nan)
        out[k] = np.array(v)
    return out


def vit_new(lr):
    out = {}
    for k, arm in VARMS.items():
        v = []
        for s in SEEDS:
            p = f'{R16}/vit/results_lr/lr{lr}/{arm}_s{s}.json'
            if os.path.isfile(p):
                j = json.load(open(p, encoding='utf-8'))
                ok = abs(float(j['peak_lr']) - float(lr)) < 1e-15 and j.get('last_logged_equals_final') in (True, 'True')
                v.append(float(j['test_acc']) if ok else np.nan)
            else:
                v.append(np.nan)
        out[k] = np.array(v)
    return out


def vit_paper():
    return {k: np.array([float(json.load(open(f'{B2}/{arm}_s{s}.json', encoding='utf-8'))['test_acc']) for s in SEEDS])
            for k, arm in VARMS.items()}


# ---------------- statistics ----------------
def complete(d):
    m = np.isfinite(d['B']) & np.isfinite(d['P']) & np.isfinite(d['A'])
    return {k: v[m] for k, v in d.items()}, [s for s, ok in zip(SEEDS, m) if ok]


def r_ci(x, y):
    n = len(x); r = np.corrcoef(x, y)[0, 1]; z = np.arctanh(r); h = 1.96 / np.sqrt(n - 3)
    return r, np.tanh(z - h), np.tanh(z + h)


def pitman_morgan(x, y):          # same formula as scripts/c08_marginal_bootstrap.py
    n = len(x)
    vr = x.var(ddof=1) / y.var(ddof=1)
    rpm = np.corrcoef(x + y, x - y)[0, 1]
    t = rpm * np.sqrt((n - 2) / (1 - rpm ** 2))
    p = 2 * stats.t.sf(abs(t), n - 2)
    r = np.corrcoef(x, y)[0, 1]
    K = 1 + 2 * (1 - r ** 2) * stats.t.ppf(.975, n - 2) ** 2 / (n - 2)
    q = np.sqrt(K * K - 1)
    return vr, p, vr * (K - q), vr * (K + q)


def fisher_diff(r_hi, n_hi, r_lo, n_lo):
    """Predicted direction r_hi > r_lo. Returns z difference, 95% interval, two-sided p."""
    d = np.arctanh(r_hi) - np.arctanh(r_lo); se = np.sqrt(1 / (n_hi - 3) + 1 / (n_lo - 3))
    return d, d - 1.96 * se, d + 1.96 * se, 2 * stats.norm.sf(abs(d) / se)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj


def summarize(task, lr, src, d):
    c, seeds = complete(d)
    n = len(seeds)
    row = dict(task=task, lr=lr, source=src, n=n, missing=','.join(str(s) for s in SEEDS if s not in seeds))
    for k in 'BPA':
        row[f'mean_{k}'] = c[k].mean(); row[f'sd_{k}'] = c[k].std(ddof=1)
    if n >= 4:
        row['r_A'], row['r_A_lo'], row['r_A_hi'] = r_ci(c['A'], c['B'])
        row['r_P'], row['r_P_lo'], row['r_P_hi'] = r_ci(c['P'], c['B'])
        row['VR'], row['VR_p'], row['VR_lo'], row['VR_hi'] = pitman_morgan(c['P'] - c['B'], c['A'] - c['B'])
    row['complete_enough'] = n >= 12
    return row, c


# ---------------- per-epoch coupling (descriptive) ----------------
def daily_spearman(days, b, x):
    """Mean over days of the cross-sectional Spearman correlation (average ranks for ties)."""
    df = pd.DataFrame({'d': days, 'b': b, 'x': x})
    g = df.groupby('d')
    df['rb'] = g.b.rank(); df['rx'] = g.x.rank()
    df['rb'] -= df.groupby('d').rb.transform('mean'); df['rx'] -= df.groupby('d').rx.transform('mean')
    s = pd.DataFrame({'d': df.d, 'xy': df.rb * df.rx, 'xx': df.rb ** 2, 'yy': df.rx ** 2}).groupby('d').sum()
    return (s.xy / np.sqrt(s.xx * s.yy)).mean()


def master_curves(lr, seeds):
    rows = []
    for s in seeds:
        f = {k: [p for d in MDIRS for p in [f'{d}/epochs/{arm}_lr{lr}_{s}.npz'] if os.path.isfile(p)] for k, arm in MARMS.items()}
        if any(len(v) == 0 for v in f.values()):
            continue
        for k, v in f.items():       # 1e-5 seed 0 is each machine's check run: the copies must be identical; keep one
            if len(v) > 1:
                z0 = np.load(v[0], allow_pickle=True)
                for other in v[1:]:
                    z1 = np.load(other, allow_pickle=True)
                    assert all(np.array_equal(z0[x], z1[x]) for x in z0.files if x.startswith(('pred_', 'ric_'))), other
                f[k] = v[:1]
        z = {k: np.load(v[0], allow_pickle=True) for k, v in f.items()}
        for k in 'PA':
            assert (z[k]['datetime'] == z['B']['datetime']).all() and (z[k]['instrument'] == z['B']['instrument']).all()
        dt = pd.to_datetime(z['B']['datetime'])
        keep = (dt >= START) & (dt <= END)
        days = dt[keep]
        dates = pd.to_datetime(z['B']['dates']); dk = (dates >= START) & (dates <= END)
        for e in z['B']['epochs']:
            rec = dict(lr=lr, seed=s, epoch=int(e))
            for k in 'PA':
                rec[f'within_spearman_{k}'] = daily_spearman(days, z['B'][f'pred_e{e}'][keep], z[k][f'pred_e{e}'][keep])
            for k in 'BPA':
                rec[f'ric611_{k}'] = z[k][f'ric_e{e}'][dk].mean()
                if int(e) == 25:   # last logged epoch must reproduce the final 611-day RankIC in the meta file
                    meta = master_meta(f'{MARMS[k]}_lr{lr}', s)[0]['ric611']
                    assert abs(rec[f'ric611_{k}'] - meta) < 1e-12, (lr, s, k, rec[f'ric611_{k}'], meta)
            rows.append(rec)
    return pd.DataFrame(rows)


def vit_curves(lr):
    rows = []
    for s in SEEDS:
        p = {k: f'{R16}/vit/results_lr/lr{lr}/{arm}_s{s}.npz' for k, arm in VARMS.items()}
        if not all(os.path.isfile(v) for v in p.values()):
            continue
        z = {k: np.load(v) for k, v in p.items()}
        for e in [k for k in z['B'].files if k.startswith('e')]:
            rec = dict(lr=lr, seed=s, epoch=int(e[1:]))
            for k in 'PA':
                rec[f'logit_pearson_{k}'] = np.corrcoef(z['B'][e].ravel(), z[k][e].ravel())[0, 1]
                rec[f'agree_{k}'] = (z['B'][e].argmax(1) == z[k][e].argmax(1)).mean()
            rows.append(rec)
    return pd.DataFrame(rows)


def cross_seed_by_epoch(df, metric):
    out = []
    for (lr, e), g in df.groupby(['lr', 'epoch']):
        g = g.dropna()
        if len(g) >= 4:
            out.append(dict(lr=lr, epoch=e, n=len(g), r_A=np.corrcoef(g[f'{metric}_A'], g[f'{metric}_B'])[0, 1],
                            r_P=np.corrcoef(g[f'{metric}_P'], g[f'{metric}_B'])[0, 1]))
    return pd.DataFrame(out)


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, data = [], {}
    # MASTER
    paper = {k: master_paper(t) for k, t in MARMS.items()}
    paper619 = {k: master_paper619(t) for k, t in MARMS.items()}
    # sanity: every machine's check run (1e-5 seed 0) reproduces the server-recorded 619-day RankIC exactly
    for d in MDIRS:
        for k, arm in MARMS.items():
            j = json.load(open(f'{d}/{arm}_lr1e-5_0_meta.json', encoding='utf-8'))
            assert j['ric619'] == paper619[k][0], (d, arm, j['ric619'], paper619[k][0])
    # size of the inference-source difference for the 611-day metric (1e-5 seeds 0-3 have both values)
    src = []
    for s in range(4):
        for k, arm in MARMS.items():
            for j in master_meta(f'{arm}_lr1e-5', s):
                src.append(dict(seed=s, arm=k, server_611=j['ric611'], paper_preds_611=paper[k][s], diff=j['ric611'] - paper[k][s]))
    src = pd.DataFrame(src); src.to_csv(f'{OUT}/r16_source_diff_611.csv', index=False, float_format='%.10g')
    print('611-day source difference (server vs paper preds), 1e-5 seeds 0-3: n=%d, max |diff| %.3g, paper SD of A-B %.3g'
          % (len(src), src['diff'].abs().max(), np.std(paper['A'] - paper['B'], ddof=1)))
    for metric, pap, key in (('611', paper, 'ric611'), ('619 (sensitivity)', paper619, 'ric619')):
        srcs = ('paper preds (local inference)', 'R16 server') if metric == '611' else ('paper, server-recorded', 'R16 server')
        for lr, sname, dd in (('1e-5', srcs[0], pap), ('1e-4', srcs[1], master_new('1e-4', key)), ('1e-3', srcs[1], master_new('1e-3', key))):
            row, c = summarize('MASTER', lr, sname, dd); row['metric'] = metric; rows.append(row); data[('MASTER', lr, metric)] = row
    # ViT
    for lr in ('1e-3', '3e-4', '1e-4'):
        row, c = summarize('ViT', lr, 'R16 (RTX 5090)', vit_new(lr)); row['metric'] = 'test acc'; rows.append(row); data[('ViT', lr)] = row
    row, _ = summarize('ViT', '1e-3', 'paper B2 (RTX PRO 6000), cross-hardware reference only', vit_paper()); row['metric'] = 'test acc'; rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{OUT}/r16_summary.csv', index=False, float_format='%.10g')

    # primary tests
    tests = []
    for name, family, key_hi, key_lo, task, hi, lo in (
            ('H1', 'primary', ('MASTER', '1e-5', '611'), ('MASTER', '1e-3', '611'), 'MASTER', '1e-5', '1e-3'),
            ('H2', 'primary', ('ViT', '1e-4'), ('ViT', '1e-3'), 'ViT', '1e-4', '1e-3'),
            ('H1', 'sensitivity 619', ('MASTER', '1e-5', '619 (sensitivity)'), ('MASTER', '1e-3', '619 (sensitivity)'), 'MASTER', '1e-5', '1e-3'),
            ('H2', 'sensitivity 619', ('ViT', '1e-4'), ('ViT', '1e-3'), 'ViT', '1e-4', '1e-3')):
        a, b = data[key_hi], data[key_lo]
        if not (a['complete_enough'] and b['complete_enough']):
            tests.append(dict(test=name, family=family, task=task, status='无法完成 (fewer than 12 complete seeds)')); continue
        dz, lo_, hi_, p = fisher_diff(a['r_A'], a['n'], b['r_A'], b['n'])
        tests.append(dict(test=name, family=family, task=task, predicted=f'r_A({hi}) > r_A({lo})', r_hi=a['r_A'], n_hi=a['n'],
                          r_lo=b['r_A'], n_lo=b['n'], z_diff=dz, z_lo=lo_, z_hi=hi_, p=p, status='done'))
    t = pd.DataFrame(tests)
    for fam in t.family.unique():      # Holm over {H1, H2} within each family
        done = (t.status == 'done') & (t.family == fam)
        if done.any():
            t.loc[done, 'p_holm'] = holm(t.loc[done, 'p'].values)
            t.loc[done, 'supported'] = (t.loc[done, 'p_holm'] < 0.05) & (t.loc[done, 'z_diff'] > 0)
    t.to_csv(f'{OUT}/r16_tests.csv', index=False, float_format='%.10g')

    # per-epoch curves (descriptive)
    mc = pd.concat([master_curves('1e-5', [0, 1, 2, 3]), master_curves('1e-4', SEEDS), master_curves('1e-3', SEEDS)])
    mc.to_csv(f'{OUT}/r16_master_epochs.csv', index=False, float_format='%.10g')
    cross_seed_by_epoch(mc, 'ric611').to_csv(f'{OUT}/r16_master_epochs_crossseed.csv', index=False, float_format='%.10g')
    vc = pd.concat([vit_curves(lr) for lr in ('1e-3', '3e-4', '1e-4')])
    vc.to_csv(f'{OUT}/r16_vit_epochs.csv', index=False, float_format='%.10g')

    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(tab[['task', 'metric', 'lr', 'source', 'n', 'missing', 'mean_B', 'mean_P', 'mean_A', 'r_A', 'r_A_lo', 'r_A_hi', 'r_P', 'VR', 'VR_lo', 'VR_hi']].to_string(index=False))
    print(); print(t.to_string(index=False))
    for k in ('within_spearman_A', 'within_spearman_P'):
        print(); print(k); print(mc.groupby(['lr', 'epoch'])[k].mean().unstack(0).round(4).to_string())
    if len(vc):
        for k in ('logit_pearson_A', 'agree_A'):
            print(); print(k); print(vc.groupby(['lr', 'epoch'])[k].mean().unstack(0).round(4).to_string())


if __name__ == '__main__':
    main()
