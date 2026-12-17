"""Export the per-run final scores used by r16_analyze.py into one small CSV for the replication package.
2026-12-15. Uses the loaders of r16_analyze.py unchanged, so the CSV holds exactly the analysed values.
Columns: task, lr, arm (B/P/A), seed, metric, value, source.
"""
import sys
import pandas as pd
import r16_analyze as R

sys.stdout.reconfigure(encoding='utf-8')
rows = []


def add(task, lr, metric, source, d):
    for k, v in d.items():
        for s, x in zip(R.SEEDS, v):
            rows.append(dict(task=task, lr=lr, arm=k, seed=s, metric=metric, value=x, source=source))


add('MASTER', '1e-5', '611', 'paper preds (local inference)', {k: R.master_paper(t) for k, t in R.MARMS.items()})
add('MASTER', '1e-5', '619 (sensitivity)', 'paper, server-recorded', {k: R.master_paper619(t) for k, t in R.MARMS.items()})
for lr in ('1e-4', '1e-3'):
    add('MASTER', lr, '611', 'R16 server', R.master_new(lr, 'ric611'))
    add('MASTER', lr, '619 (sensitivity)', 'R16 server', R.master_new(lr, 'ric619'))
for lr in ('1e-3', '3e-4', '1e-4'):
    add('ViT', lr, 'test acc', 'R16 (RTX 5090)', R.vit_new(lr))
add('ViT', '1e-3', 'test acc', 'paper B2 (RTX PRO 6000), cross-hardware reference only', R.vit_paper())
df = pd.DataFrame(rows)
assert df.value.notna().all() and len(df) == 10 * 3 * 16
df.to_csv(f'{R.OUT}/r16_per_run.csv', index=False, float_format='%.17g')
print(len(df), 'rows written')
