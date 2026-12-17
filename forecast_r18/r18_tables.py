"""Pre-specified forecasting experiment (Section "Pre-specified evidence beyond stock ranking", Table tab:forecast).
CPU replay from saved per-run scores; no retraining, no SciPy.
  python forecast_r18/r18_tables.py [OUT_DIR]        (from the package root; default OUT_DIR = recomputed)
Inputs : forecast_r18/per_run.csv (one row per run: dataset, arm, seed, final test MSE/MAE, GPU, checksums)
Outputs: OUT_DIR/forecast_summary.csv, OUT_DIR/table_forecast.tex
Statistics come from run_code/analyze.py (the analysis run on the raw outputs): r_P, r_A, VR = Var(P-B)/Var(A-B)
with the Pitman-Morgan test and interval, Holm over the two datasets, and the planning projection for a
difference of 1% of the baseline MSE. The plan and deviation log are protocols/R18_*.md.
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'run_code'))
import analyze as A          # noqa: E402

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'recomputed'
ARMS = ('base', 'plain', 'aligned')


def summaries():
    runs = {}
    with open(HERE / 'per_run.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            runs[(r['dataset'], int(r['seed']), r['arm'])] = r
    rows = []
    for ds in ('ETTm1', 'weather'):
        complete = {}
        for s in range(16):
            trio = [runs[(ds, s, a)] for a in ARMS]
            if len({t['gpu'] for t in trio}) != 1 or len({t['data_order_sha256'] for t in trio}) != 1:
                raise ValueError(f'{ds} seed {s}: arms not paired on one GPU and data order')
            if trio[0]['init_backbone_sha256'] != trio[2]['init_backbone_sha256']:
                raise ValueError(f'{ds} seed {s}: aligned backbone does not start from the baseline')
            complete[s] = [float(t['test_mse']) for t in trio]
        rows.append(A.summarize(ds, complete, []))
    A.holm(rows)
    return rows


def sci(p):
    p = float(p)
    if p >= 0.001:
        return f'{p:.3f}'
    m, e = f'{p:.1e}'.split('e')
    return f'{m}\\times10^{{{int(e)}}}'


def v(x):
    x = float(x)
    return f'{x:.1f}' if x >= 10 else f'{x:.2f}'


def table(rows):
    rows = {r['dataset']: r for r in rows}
    L = [r'\begin{table}[t]', r'\centering', r'\small',
         r'\caption{Pre-specified forecasting experiment (16 seeds per arm, 336 input steps, 96 output steps). B: baseline PatchTST-style forecaster; P: plain same-seed extension; A: aligned extension, both with a gated MLP adapter. Scores are test MSE on the standardised scale (Adam, learning rate $10^{-4}$, 20 epochs). $r_P$, $r_A$: correlation across seeds of the extension' + "'" + r's MSE with the baseline' + "'" + r's. VR: $\mathrm{Var}(P-B)/\mathrm{Var}(A-B)$ with a Pitman--Morgan 95\% interval; Holm adjusts the two-sided $p$-values over the two datasets. $n_{80}$: planning projection of seeds per arm to detect a difference of 1\% of the baseline MSE with 80\% power (paired $t$, $\alpha=0.05$), plain / aligned.}',
         r'\label{tab:forecast}', r'\setlength{\tabcolsep}{4.5pt}', r'\begin{tabular}{lcrrccc}', r'\toprule',
         r'Dataset & Baseline MSE & $r_P$ & $r_A$ & VR [95\% CI] & Holm $p$ & $n_{80}$ \\', r'\midrule']
    for name, label in (('ETTm1', 'ETTm1'), ('weather', 'Weather')):
        r = rows[name]
        assert int(r['n']) == 16 and not r['missing']
        L.append(f"{label} & {float(r['B_MSE']):.4f} ({float(r['B_SD']):.4f}) & {float(r['r_P']):.2f} & {float(r['r_A']):.2f} & "
                 f"{v(r['VR'])} [{v(r['VR_lo95'])}, {v(r['VR_hi95'])}] & ${sci(r['p_Holm'])}$ & "
                 f"{r['P_planning_n80_delta_1pct']} / {r['A_planning_n80_delta_1pct']} \\\\")
    L += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    return '\n'.join(L) + '\n'


def main():
    OUT.mkdir(exist_ok=True)
    rows = summaries()
    with open(OUT / 'forecast_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (OUT / 'table_forecast.tex').write_text(table(rows), encoding='utf-8', newline='\n')
    return rows


if __name__ == '__main__':
    for r in main():
        print(r['dataset'], 'VR', round(r['VR'], 4), 'Holm p', round(r['p_Holm'], 5))
