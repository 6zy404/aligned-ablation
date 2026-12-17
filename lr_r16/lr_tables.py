"""Pre-specified learning-rate experiment (Section "Learning rate and coupling", Table tab:lr).
CPU replay from saved per-run scores; no retraining.
  python lr_r16/lr_tables.py [OUT_DIR]          (from the package root; default OUT_DIR = recomputed)
Inputs : lr_r16/per_run.csv  (one row per run: task, lr, arm B/P/A, seed, metric, value, source)
Outputs: OUT_DIR/lr_summary.csv, OUT_DIR/lr_tests.csv, OUT_DIR/table_lr.tex
Statistics as in the protocol (protocols/R16_预设方案.md): r_A, r_P = Pearson correlation over seeds of the
extension's score with the baseline's (Fisher-z 95% interval); VR = Var(P-B)/Var(A-B) with a Pitman-Morgan 95% interval;
H1 r_A(1e-5) > r_A(1e-3) for MASTER, H2 r_A(1e-4) > r_A(1e-3) for the ViT, Fisher-z difference, two-sided, Holm over
{H1, H2}. Sensitivity: H1 with the 619-day RankIC recorded on the training GPU.
The original analysis, which reads the raw run outputs, is lr_r16/r16_analyze.py (needs model outputs not shipped).
"""
import math, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'vit_cifar10'))
from analyze_b2 import critical, t_two_sided      # SciPy-free t quantile and tail (Gauss-Legendre quadrature)
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'recomputed'
LRTEX = {'1e-5': '$10^{-5}$', '1e-4': '$10^{-4}$', '3e-4': '$3\\times10^{-4}$', '1e-3': '$10^{-3}$'}


def r_ci(x, y):
    n = len(x); r = np.corrcoef(x, y)[0, 1]; z = np.arctanh(r); h = 1.96 / np.sqrt(n - 3)
    return r, np.tanh(z - h), np.tanh(z + h)


def pitman_morgan(x, y):
    n = len(x)
    vr = x.var(ddof=1) / y.var(ddof=1)
    rpm = np.corrcoef(x + y, x - y)[0, 1]
    t = rpm * np.sqrt((n - 2) / (1 - rpm ** 2))
    p = t_two_sided(float(t), n - 2)
    r = np.corrcoef(x, y)[0, 1]
    K = 1 + 2 * (1 - r ** 2) * critical(n - 2) ** 2 / (n - 2)
    q = np.sqrt(K * K - 1)
    return vr, p, vr * (K - q), vr * (K + q)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1, run)
    return adj


def summary(df):
    rows = []
    for (task, metric, lr, source), g in df.groupby(['task', 'metric', 'lr', 'source'], sort=False):
        w = g.pivot(index='seed', columns='arm', values='value')
        w = w.dropna()
        row = dict(task=task, metric=metric, lr=lr, source=source, n=len(w))
        for k in 'BPA':
            row[f'mean_{k}'] = w[k].mean(); row[f'sd_{k}'] = w[k].std(ddof=1)
        row['r_A'], row['r_A_lo'], row['r_A_hi'] = r_ci(w.A.values, w.B.values)
        row['r_P'], row['r_P_lo'], row['r_P_hi'] = r_ci(w.P.values, w.B.values)
        row['VR'], row['VR_p'], row['VR_lo'], row['VR_hi'] = pitman_morgan((w.P - w.B).values, (w.A - w.B).values)
        rows.append(row)
    return pd.DataFrame(rows)


def tests(S):
    def get(task, metric, lr):
        r = S[(S.task == task) & (S.metric == metric) & (S.lr == lr) & ~S.source.str.startswith('paper B2')]
        assert len(r) == 1, (task, metric, lr); return r.iloc[0]
    out = []
    for fam, m1 in (('primary', '611'), ('sensitivity 619', '619 (sensitivity)')):
        for name, task, metric, hi, lo in (('H1', 'MASTER', m1, '1e-5', '1e-3'), ('H2', 'ViT', 'test acc', '1e-4', '1e-3')):
            a, b = get(task, metric, hi), get(task, metric, lo)
            d = np.arctanh(a.r_A) - np.arctanh(b.r_A); se = np.sqrt(1 / (a.n - 3) + 1 / (b.n - 3))
            out.append(dict(test=name, family=fam, task=task, r_hi=a.r_A, n_hi=a.n, r_lo=b.r_A, n_lo=b.n,
                            z_diff=d, z_lo=d - 1.96 * se, z_hi=d + 1.96 * se, p=math.erfc(abs(d) / se / math.sqrt(2))))
    T = pd.DataFrame(out)
    for fam in T.family.unique():
        m = T.family == fam
        T.loc[m, 'p_holm'] = holm(T.loc[m, 'p'].values)
        T.loc[m, 'supported'] = (T.loc[m, 'p_holm'] < 0.05) & (T.loc[m, 'z_diff'] > 0)
    return T


def f(x):
    return f'{x:.2f}'.replace('-', '$-$') if x < 0 else f'{x:.2f}'


def v(x):
    return f'{x:.1f}' if x >= 10 else f'{x:.2f}'


def sci(p):
    m, e = f'{p:.1e}'.split('e')
    return f'{m}\\times10^{{{int(e)}}}'


def table(S, T):
    rows = []
    for task, metric, lrs in (('MASTER', '611', ['1e-5', '1e-4', '1e-3']), ('ViT', 'test acc', ['1e-3', '3e-4', '1e-4'])):
        for lr in lrs:
            r = S[(S.task == task) & (S.metric == metric) & (S.lr == lr) & ~S.source.str.startswith('paper B2')].iloc[0]
            assert r.n == 16
            base = f'{r.mean_B:.4f}'.replace('-', '$-$') if task == 'MASTER' else f'{r.mean_B:.1f}\\%'
            rows.append((task, lr, base, r))
    tp = T[T.family == 'primary'].set_index('test'); h1, h2 = tp.loc['H1'], tp.loc['H2']
    L = [r'\begin{table}[t]', r'\centering', r'\small',
         (r'\caption{Pre-specified learning-rate experiment (16 seeds per arm and learning rate). B: baseline; P: plain same-seed extension; A: aligned extension. MASTER: industry graph on CSI300, mean RankIC over 611 test days, Adam, 25 epochs; the $10^{-5}$ rows are the runs of Table~\ref{tab:main}. ViT: gated MLP adapter on CIFAR-10, test accuracy, peak learning rate of AdamW with the original warm-up and cosine schedule, 30 epochs; the three ViT learning rates were trained on the same GPU model and PyTorch version (RTX 5090, PyTorch 2.9.1). The row marked $\dagger$ gives, for reference only, the original runs of Section~\ref{sec:vit} with the same code on another GPU model and PyTorch version (RTX PRO 6000, PyTorch 2.8); it is not part of the tests. With hardware and software fixed the runs are reproducible bit for bit, so the difference between the two $10^{-3}$ rows comes from the change of hardware and software, which perturbs the numerics of training like another random draw. Only the learning rate differs within a task. $r_P$, $r_A$: correlation across seeds of the extension@@s score with the baseline@@s, with a Fisher-$z$ 95\% interval for $r_A$. VR: $\mathrm{Var}(P-B)/\mathrm{Var}(A-B)$ with a Pitman--Morgan 95\% interval. Tests: difference of Fisher-$z$ transformed $r_A$, two-sided, Holm over H1 and H2.}').replace('@@', "'"),
         r'\label{tab:lr}', r'\setlength{\tabcolsep}{5pt}', r'\begin{tabular}{llrrcc}', r'\toprule',
         r'Task & Learning rate & Baseline B & $r_P$ & $r_A$ [95\% CI] & VR [95\% CI] \\', r'\midrule']
    for i, (task, lr, base, r) in enumerate(rows):
        if i == 3:
            L.append(r'\addlinespace')
        name = task if i in (0, 3) else ''
        L.append(f'{name} & {LRTEX[lr]} & {base} & {f(r.r_P)} & {f(r.r_A)} [{f(r.r_A_lo)}, {f(r.r_A_hi)}] & {v(r.VR)} [{v(r.VR_lo)}, {v(r.VR_hi)}] \\\\')
    b2 = S[(S.task == 'ViT') & (S.metric == 'test acc') & (S.lr == '1e-3') & S.source.str.startswith('paper B2')]
    assert len(b2) == 1 and b2.iloc[0].n == 16; b2 = b2.iloc[0]
    L.append(f' & {LRTEX["1e-3"]}$^\\dagger$ & {b2.mean_B:.1f}\\% & {f(b2.r_P)} & {f(b2.r_A)} [{f(b2.r_A_lo)}, {f(b2.r_A_hi)}] & {v(b2.VR)} [{v(b2.VR_lo)}, {v(b2.VR_hi)}] \\\\')
    L.append(r'\midrule')
    L.append(f'\\multicolumn{{6}}{{l}}{{H1, MASTER, $r_A(10^{{-5}})>r_A(10^{{-3}})$: $\\Delta z={h1.z_diff:.2f}$ [{h1.z_lo:.2f}, {h1.z_hi:.2f}], Holm $p={sci(h1.p_holm)}$}} \\\\')
    L.append(f'\\multicolumn{{6}}{{l}}{{H2, ViT, $r_A(10^{{-4}})>r_A(10^{{-3}})$: $\\Delta z={h2.z_diff:.2f}$ [{h2.z_lo:.2f}, {h2.z_hi:.2f}], Holm $p={sci(h2.p_holm)}$}} \\\\')
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L) + '\n'


def main():
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(HERE / 'per_run.csv', dtype={'lr': str})
    S = summary(df); T = tests(S)
    S.to_csv(OUT / 'lr_summary.csv', index=False, float_format='%.10g')
    T.to_csv(OUT / 'lr_tests.csv', index=False, float_format='%.10g')
    (OUT / 'table_lr.tex').write_text(table(S, T), encoding='utf-8', newline='\n')
    return S, T


if __name__ == '__main__':
    S, T = main()
    print(T[['test', 'family', 'r_hi', 'r_lo', 'z_diff', 'p_holm', 'supported']].to_string(index=False))
