"""c09: two figures requested in the advisor's review of 2026-12-15 (Section 3, writing and structure).
2026-12-15. No retraining; style and colours as paper_figs.py (validated palette slots 1-2).
  fig_streams.pdf   schematic: how a module shifts the backbone's random draws under plain same-seed pairing and
                    how alignment keeps them identical (illustration of Section 5.1 and Algorithm 1; not data).
  fig_seedcurve.pdf projected seeds per arm against the target RankIC difference, plain vs aligned, industry graph on
                    CSI300 and CSI800 (SDs from c03_budget.csv; band = projection at the chi-square 95% endpoints of the SD).
Output into analysis/ (requires numpy, pandas, scipy, matplotlib).
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats

from pathlib import Path
HERE = Path(__file__).resolve().parents[1] / 'analysis'
OUT = HERE
C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#ffffff'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.6,
                     'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK2,
                     'ytick.labelcolor': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'pdf.fonttype': 42, 'figure.facecolor': SURF, 'axes.facecolor': SURF})

# ------------------------------------------------------------------ figure: random streams
BACK, BACK2, MOD = '#d6e6f8', '#a9cbf0', '#fbd3bf'   # light tints of C1 (backbone) and C2 (module)


def box(ax, x, y, w, txt, fc, ec=AXIS, hatch=None, tc=INK, lw=0.6):
    ax.add_patch(FancyBboxPatch((x + 0.03, y - 0.32), w - 0.06, 0.64, boxstyle='round,pad=0,rounding_size=0.08',
                                fc=fc, ec=ec, lw=lw, hatch=hatch))
    ax.text(x + w / 2, y, txt, ha='center', va='center', fontsize=6.6, color=tc)


def row_label(ax, y, txt):
    ax.text(-0.15, y, txt, ha='right', va='center', fontsize=6.8, color=INK2)


fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), gridspec_kw=dict(wspace=0.42))
for ax in axes:
    ax.set_xlim(-0.1, 7.3); ax.set_ylim(-1.45, 5.0); ax.axis('off')
SH = dict(fc=SURF, ec=C2, hatch='////', tc=INK, lw=1.0)   # shifted backbone draw

# (a) plain same-seed pairing
ax = axes[0]
ax.set_title('(a) Plain same-seed pairing', loc='left', fontsize=7.8, color=INK, pad=2)
row_label(ax, 4.2, 'B, initial values\n(CPU stream)')
for i, t in enumerate(['$W_1$', '$W_2$', '$W_3$', '$W_4$']):
    box(ax, i * 1.4, 4.2, 1.4, t, BACK)
row_label(ax, 3.3, 'E, initial values')
box(ax, 0, 3.3, 1.4, '$W_1$', BACK); box(ax, 1.4, 3.3, 1.3, 'module', MOD)
for i, t in enumerate(["$W_2'$", "$W_3'$", "$W_4'$"]):
    box(ax, 2.7 + i * 1.4, 3.3, 1.4, t, **SH)
row_label(ax, 1.9, 'B, dropout masks\n(CUDA stream)')
for i, t in enumerate(['$m_1$', '$m_2$', '$m_3$', '$m_4$']):
    box(ax, i * 1.4, 1.9, 1.4, t, BACK2)
row_label(ax, 1.0, 'E, dropout masks')
box(ax, 0, 1.0, 1.4, '$m_1$', BACK2); box(ax, 1.4, 1.0, 1.3, 'module', MOD)
for i, t in enumerate(["$m_2'$", "$m_3'$", "$m_4'$"]):
    box(ax, 2.7 + i * 1.4, 1.0, 1.4, t, **SH)
ax.text(0, -0.95, 'Hatched: backbone draws shifted by the module,\nso the two backbones start and train differently.',
        fontsize=6.6, color=INK2, va='center')

# (b) aligned
ax = axes[1]
ax.set_title('(b) Aligned pairing (Algorithm 1)', loc='left', fontsize=7.8, color=INK, pad=2)
row_label(ax, 4.2, 'B, initial values\n(CPU stream)')
for i, t in enumerate(['$W_1$', '$W_2$', '$W_3$', '$W_4$']):
    box(ax, i * 1.4, 4.2, 1.4, t, BACK)
ax.text(5.65, 4.2, '$S_1$', fontsize=6.8, color=INK2, va='center')
row_label(ax, 3.3, 'E, initial values')
for i, t in enumerate(['$W_1$', '$W_2$', '$W_3$', '$W_4$']):
    box(ax, i * 1.4, 3.3, 1.4, t, BACK)
box(ax, 5.6, 3.3, 1.3, 'module', MOD)
ax.annotate('', xy=(5.6, 3.68), xytext=(5.6, 4.6), arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.6, ls=(0, (2, 2))))
row_label(ax, 1.9, 'B, dropout masks\n(CUDA stream)')
for i, t in enumerate(['$m_1$', '$m_2$', '$m_3$', '$m_4$']):
    box(ax, i * 1.4, 1.9, 1.4, t, BACK2)
row_label(ax, 1.0, 'E, dropout masks')
for i, t in enumerate(['$m_1$', '$m_2$', '$m_3$', '$m_4$']):
    box(ax, i * 1.4, 1.0, 1.4, t, BACK2)
box(ax, 5.6, 1.0, 1.3, 'module', MOD, ec=C2, lw=1.0)
ax.text(6.25, 0.45, 'private generator\n(seed $s+7919$)', ha='center', va='top', fontsize=6.0, color=INK2)
ax.text(0, -0.95, 'Backbone weights copied from B, module drawn after $S_1$;\nidentical backbone masks.',
        fontsize=6.6, color=INK2, va='center')
fig.savefig(f'{OUT}/fig_streams.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(f'{HERE}/c09_fig_streams.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
plt.close(fig)


# ------------------------------------------------------------------ figure: seeds vs target difference
def n_needed(sd, delta, alpha=0.05, power=0.8):   # same algorithm as c03_budget_table.py
    for n in range(2, 20000):
        df = n - 1; nc = delta / (sd / np.sqrt(n)); tc = stats.t.ppf(1 - alpha / 2, df)
        lo = stats.nct.cdf(-tc, df, nc)
        if stats.nct.sf(tc, df, nc) + (lo if np.isfinite(lo) else 0.0) >= power:
            return n
    return np.nan


LO_F, HI_F = np.sqrt(15 / stats.chi2.ppf(.975, 15)), np.sqrt(15 / stats.chi2.ppf(.025, 15))
b = pd.read_csv(f'{HERE}/c03_budget.csv', float_precision='round_trip')
deltas = np.round(np.arange(0.0005, 0.00501, 0.00025), 6)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True, gridspec_kw=dict(wspace=0.08))
rows = []
for ax, pool, nm in zip(axes, ('csi300', 'csi800'), ('CSI300', 'CSI800')):
    r = b[(b.pool == pool) & (b.module == 'Industry graph')].iloc[0]
    for sd, col, lab in ((r.sd_plain, C2, 'plain'), (r.sd_aligned, C1, 'aligned')):
        n = np.array([n_needed(sd, d) for d in deltas]); lo = np.array([n_needed(sd * LO_F, d) for d in deltas])
        hi = np.array([n_needed(sd * HI_F, d) for d in deltas])
        ax.fill_between(deltas * 1e3, lo, hi, color=col, alpha=0.15, lw=0)
        ax.plot(deltas * 1e3, n, color=col, lw=2, solid_capstyle='round', zorder=3)
        i2 = int(np.where(np.isclose(deltas, 0.002))[0][0])
        ax.scatter([2.0], [n[i2]], s=18, color=col, edgecolors=SURF, linewidths=0.7, zorder=4)
        ax.annotate('%d' % n[i2], (2.0, n[i2]), xytext=(5, 4), textcoords='offset points', fontsize=6.8, color=INK2)
        ax.text(deltas[-1] * 1e3 + 0.06, n[-1], lab, color=INK2, fontsize=6.8, va='center')
        rows += [dict(pool=pool, design=lab, delta=d, n=x, n_lo=l, n_hi=h) for d, x, l, h in zip(deltas, n, lo, hi)]
    ax.set_yscale('log'); ax.set_xlim(0.4, 5.6); ax.set_ylim(2, 5000)
    ax.set_title('Industry graph vs MASTER, %s' % nm, loc='left', fontsize=7.8, color=INK, pad=3)
    ax.set_xlabel('Target RankIC difference ($10^{-3}$)')
    ax.axvline(2.0, color=AXIS, lw=0.8, ls=(0, (2, 2)), zorder=1)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel('Projected seeds per arm (log scale)')
axes[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: '%g' % v))
fig.savefig(f'{OUT}/fig_seedcurve.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(f'{HERE}/c09_fig_seedcurve.png', dpi=200, bbox_inches='tight', pad_inches=0.02)
pd.DataFrame(rows).to_csv(f'{HERE}/c09_seedcurve.csv', index=False)
chk = pd.DataFrame(rows)
for pool in ('csi300', 'csi800'):
    for lab in ('plain', 'aligned'):
        x = chk[(chk.pool == pool) & (chk.design == lab) & np.isclose(chk.delta, 0.002)].iloc[0]
        print(pool, lab, 'n at 0.002 =', x.n, '(', x.n_lo, '-', x.n_hi, ')')
print('max plain n:', chk[chk.design == 'plain'].n_hi.max())
