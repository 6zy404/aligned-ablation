"""论文共用图（两个方向通用）。所用数字先与数字台账核对（#19 #25 #26 #32 #34 #35），不符即停止。
  图 1 paper/fig_matched.{pdf,png}：逐种子配对差值——三种比较方式（匹配对照 真实图−随机图 / 共享初始化 真实图_si−MASTER / 普通基线 真实图 GAT−MASTER），CSI300 与 CSI800 并排，同一纵轴。
  图 2 paper/fig_pairing.{pdf,png}：同种子相关——(a) 真实图 vs 随机图，(b) GAT vs MASTER（CSI300；(a)(b) 坐标范围相同），
       (c) 7 个配置两两之间的同种子 Spearman 相关（CSI300 / CSI800 各 21 对）。
  图 3 paper/fig_ensemble.{pdf,png}：集成规模 k 与差值——真实图−随机图、真实图−MASTER，两个股票池（数据 ens_compare*.csv）。
配色：dataviz 参考调色板前三槽，白底 all-pairs 已验证（CVD ΔE 9.2，常视 24.0）；#1baf7a 对比度 2.82<3:1 → 用到处一律直接标注。
新算出的数字（图 2 的 Spearman）写入 paper/fig_numbers.csv。
2026-10-11（主口径改为 611 天）：全部台账核对值改为 611 天台账（#10 #11 #19 #25 #26 #29 #32 #34 #35 #37 #40），
  只能在 w611/ 镜像中运行（cd w611 && PYTHONIOENCODING=utf-8 python ../paper_figs.py，
  图写到 w611/paper/）；在 MASTER/ 下运行会直接停止。619 天版本原样保存在 paper/_bak_611_1011/paper_figs.py。
  例外：图 3(b) SWA 没有 611 天版本（SWA 平均权重未保存，台账 #24），固定读脚本所在目录（MASTER/）下的原始 619 天文件
  backup_server/results_B/base_swa_* 与 backup_server/results_csi300/base_*，面板标题注明 619 天。
  图 2(a)(b) 的 Pearson r 改印三位小数（611 天 GAT vs MASTER 为 −0.28475，两位小数印 −0.28，台账写 −0.285）。
2026-10-12 第五轮（SPEC5 第 4 节，复核报告 A7）：fig_subsample（本脚本「图 4」，论文图 2）面板 (a) 分「Plain」「Aligned」两段，
  对齐设计 = 真实图_si − MASTER（611 天，results_SI300 / results_SI800），与普通设计一样从同样 16 个种子穷举 n 子集，
  两段的 n 相同；(b) SWA（619 天）与 (c) 匹配对照不变；三个面板共用纵轴。新增 #76 核对（对齐 n=3/5/8 的 5–95% 区间宽与
  为负比例、普通 n=8 的区间宽），打印在 #47 核对之后（paper_figs_output.txt 第 54–67 行核对、第 68–79 行信息），
  原有第 1–53 行（#29 第 31–33 行、#37 第 39–47 行、#47(d) 第 48–53 行）不变。"""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

C1, C2, C3 = '#2a78d6', '#eb6834', '#1baf7a'
INK, INK2, MUTED, GRID, AXIS, SURF = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7', '#ffffff'
MINUS = chr(8722)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': AXIS, 'axes.linewidth': 0.6,
                     'axes.labelcolor': INK2, 'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK2,
                     'ytick.labelcolor': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'grid.linestyle': '-', 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
                     'pdf.fonttype': 42, 'figure.facecolor': SURF, 'axes.facecolor': SURF})
DOT = dict(s=18, linewidths=0.7, edgecolors=SURF, zorder=3)   # >=8px 圆点 + 表面色描边环
LBL = dict(color=INK2, zorder=6, bbox=dict(boxstyle='round,pad=0.15', fc=SURF, ec='none'))
R = 'backup_server'
R619 = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'backup_server')   # 2026-10-11：只给图 3(b) SWA 用（619 天原始文件）
# 2026-10-11：核对值是 611 天台账 → 只在 w611/ 镜像中运行（其 ens_compare_preds.npz 带 dates 键，611 天，2020-07-01 起）
with np.load('ens_compare_preds.npz') as _z:
    if 'dates' not in _z.files:
        raise SystemExit('本脚本的台账核对值为 611 天口径，须在 w611/ 中运行；619 天版本见 paper/_bak_611_1011/paper_figs.py')
    _d = _z['dates']
    assert len(_d) == 611 and str(_d[0]) == '2020-07-01' and str(_d[-1]) == '2022-12-30', ('w611 镜像不是 611 天', len(_d), _d[0], _d[-1])
    assert len(_z['cut']) == 612, ('cut 长度不是 612', len(_z['cut']))
print('611 天口径：w611 镜像 %s..%s，%d 天；图 3(b) SWA 读 619 天原始文件 %s' % (_d[0], _d[-1], len(_d), R619))
T = ['gru158', 'gru221', 'lstm158', 'lstm221', 'transformer158', 'transformer221', 'base']
rd = lambda p: float(pd.read_csv(p).RankIC.iloc[0])
fmt = lambda x, f='%.2f': (f % x).replace('-', MINUS)
U = {}
for u, rb in (('csi300', 'results_B'), ('csi800', 'results_B800')):
    U[u] = dict(base=np.array([rd('%s/results_%s/base_%d.csv' % (R, u, s)) for s in range(16)]),
                gat=np.array([rd('%s/%s/graph_gat_%d.csv' % (R, rb, s)) for s in range(16)]),
                rnd=np.array([rd('%s/%s/graph_gat_rand_%d.csv' % (R, rb, s)) for s in range(16)]))
    U[u]['si'] = np.array([rd('%s/results_SI%s/graph_gat_si_%d.csv' % (R, u[3:], s)) for s in range(16)])
    U[u]['dm'], U[u]['dp'] = U[u]['gat'] - U[u]['rnd'], U[u]['gat'] - U[u]['base']
    U[u]['ds'] = U[u]['si'] - U[u]['base']          # 共享初始化后与原版 MASTER 的配对差（台账 #40）
cross = {}
for u in U:
    Mx = pd.DataFrame({t: [rd('%s/results_%s/%s_%d.csv' % (R, u, t, s)) for s in range(16)] for t in T})
    cross[u] = Mx.corr(method='spearman').values[np.triu_indices(7, 1)]

BAD = []
def chk(item, what, got, want, tol):
    ok = abs(got - want) <= tol
    print('  %s %-4s %-32s 算得 %-10.4g 台账 %-10.4g' % ('OK ' if ok else '**不符**', item, what, got, want))
    if not ok: BAD.append(what)

print('=== 核对台账（2026-10-11 起为 611 天台账值）===')
c3, c8 = U['csi300'], U['csi800']
chk('#26', 'CSI300 真−随 均值', c3['dm'].mean(), .00292, 5e-6)
chk('#26', 'CSI300 真−随 >0 个数', (c3['dm'] > 0).sum(), 16, 0)
chk('#26', 'CSI300 真−随 差值 SD', c3['dm'].std(ddof=1), .00153, 5e-6)
chk('#26', 'CSI300 真 vs 随 Pearson', np.corrcoef(c3['gat'], c3['rnd'])[0, 1], .942, 5e-4)
chk('#25', 'CSI300 真−基线 均值', c3['dp'].mean(), .00301, 5e-6)
chk('#25', 'CSI300 真−基线 >0 个数', (c3['dp'] > 0).sum(), 13, 0)
chk('#25', 'CSI300 GAT vs 基线 Pearson', np.corrcoef(c3['gat'], c3['base'])[0, 1], -.285, 5e-4)   # 2026-10-11：台账给三位小数，容差由 5e-3 收紧
chk('#26', 'CSI300 真−基线 差值 SD', c3['dp'].std(ddof=1), .00719, 5e-6)   # 2026-10-11 新增
chk('#34', 'CSI800 真−随 均值', c8['dm'].mean(), .00308, 5e-6)
chk('#34', 'CSI800 真−随 >0 个数', (c8['dm'] > 0).sum(), 16, 0)
chk('#34', 'CSI800 真−随 差值 SD', c8['dm'].std(ddof=1), .00125, 5e-6)
chk('#34', 'CSI800 真 vs 随 同种子相关', np.corrcoef(c8['gat'], c8['rnd'])[0, 1], .984, 5e-4)
chk('#34', 'CSI800 真−基线 均值', c8['dp'].mean(), .00247, 5e-6)
chk('#34', 'CSI800 真−基线 >0 个数', (c8['dp'] > 0).sum(), 10, 0)
chk('#40', 'CSI800 真−基线 差值 SD', c8['dp'].std(ddof=1), .00600, 5e-6)   # 2026-10-11：611 值记在 #40「对照（不共享）」
chk('#40', 'CSI800 GAT vs 基线 Pearson', np.corrcoef(c8['gat'], c8['base'])[0, 1], .511, 5e-4)   # 2026-10-11 新增
chk('#19', 'CSI300 同种子 Spearman 均值', cross['csi300'].mean(), .248, 5e-4)
chk('#19', 'CSI800 同种子 Spearman 均值', cross['csi800'].mean(), .500, 5e-4)
chk('#40', 'CSI300 共享初始化 真−MASTER 均值', c3['ds'].mean(), .00292, 5e-6)
chk('#40', 'CSI300 共享初始化 差值 SD', c3['ds'].std(ddof=1), .00103, 5e-6)
chk('#40', 'CSI300 共享初始化 >0 个数', (c3['ds'] > 0).sum(), 16, 0)   # 2026-10-11 新增
chk('#40', 'CSI800 共享初始化 真−MASTER 均值', c8['ds'].mean(), .00330, 5e-6)
chk('#40', 'CSI800 共享初始化 差值 SD', c8['ds'].std(ddof=1), .00094, 5e-6)
chk('#40', 'CSI800 共享初始化 >0 个数', (c8['ds'] > 0).sum(), 16, 0)   # 2026-10-11 新增
ENS = {u: pd.read_csv('ens_compare%s.csv' % ('' if u == 'csi300' else '_' + u)) for u in U}
E = {}
for u, d in ENS.items():
    g = d.groupby('k')
    E[u] = pd.DataFrame(dict(rr=g.apply(lambda x: (x.real - x['rand']).mean()), rb=g.apply(lambda x: (x.real - x.base).mean())))
chk('#32', 'CSI300 集成 k=16 真−随', E['csi300'].loc[16, 'rr'], .00371, 5e-6)
chk('#32', 'CSI300 集成 k=16 真−基线', E['csi300'].loc[16, 'rb'], .00420, 5e-6)
chk('#35', 'CSI800 集成 k=16 真−随', E['csi800'].loc[16, 'rr'], .00345, 5e-6)
chk('#35', 'CSI800 集成 k=16 真−基线', E['csi800'].loc[16, 'rb'], .00259, 5e-6)
sp_m, sp_p = stats.spearmanr(c3['gat'], c3['rnd'])[0], stats.spearmanr(c3['gat'], c3['base'])[0]
chk('#29', 'CSI300 真 vs 随 Spearman', sp_m, .903, 5e-4)    # 2026-10-11 新增（611 天台账 #29）
chk('#29', 'CSI300 GAT vs MASTER Spearman', sp_p, -.112, 5e-4)
if BAD: raise SystemExit('与台账不符，停止：%s' % BAD)
pd.DataFrame([dict(item='CSI300 真实图 vs 随机图 Spearman（逐种子，n=16）', value=sp_m),
              dict(item='CSI300 GAT vs MASTER Spearman（逐种子，n=16）', value=sp_p)]).to_csv('paper/fig_numbers.csv', index=False)
print('  图 2 用的 Spearman（台账 #29）：真实图 vs 随机图 %.3f；GAT vs MASTER %.3f' % (sp_m, sp_p))

# ---------------- 图 1：配对差值，三种比较方式 × 两个股票池（2026-09-20 加入共享初始化列，台账 #40）----------------
fig, ax = plt.subplots(figsize=(6.6, 2.9))
jit = (np.arange(16) - 7.5) * 0.016
POS = (0, 1.1, 2.2, 3.9, 5.0, 6.1)
KEYS = (('csi300', 'dm'), ('csi300', 'ds'), ('csi300', 'dp'), ('csi800', 'dm'), ('csi800', 'ds'), ('csi800', 'dp'))
for x, (u, key) in zip(POS, KEYS):
    d = U[u][key]
    ax.scatter(x + jit, d, color=C1, **DOT)
    ax.plot([x - 0.22, x + 0.22], [d.mean()] * 2, color=INK, lw=1.4, solid_capstyle='round', zorder=4)
    ax.annotate(('%s' + chr(10) + 'SD %.4f' + chr(10) + '%d/16 > 0') % (fmt(d.mean(), '%+.4f'), d.std(ddof=1), (d > 0).sum()),
                (x, 0.99), xycoords=('data', 'axes fraction'), ha='center', va='top', fontsize=6.4, **LBL)
ax.axhline(0, color=AXIS, lw=0.9, zorder=2)
ax.set_ylim(top=max(U[u][k].max() for u in U for k in ('dm', 'dp', 'ds')) + 0.009)   # 给顶部标注留出空间
ax.set_xticks(POS, ['Matched', 'Aligned', 'Plain'] * 2)   # 2026-09-24 术语与正文统一（matched / aligned / plain）
for x, u in ((1.1, 'CSI300'), (5.0, 'CSI800')):
    ax.text(x, 1.02, u, transform=ax.get_xaxis_transform(), ha='center', va='bottom', color=INK, fontsize=8.2)
ax.set_xlim(-0.5, 6.6); ax.set_ylabel('Per-seed RankIC difference'); ax.grid(axis='x', visible=False)
fig.savefig('paper/fig_matched.pdf'); fig.savefig('paper/fig_matched.png'); plt.close(fig)

# ---------------- 图 2：同种子相关 ----------------
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw=dict(width_ratios=[1, 1, 1.15], wspace=0.42))
allv = np.r_[c3['gat'], c3['rnd'], c3['base']]; lo, hi = allv.min() - 0.002, allv.max() + 0.002
PANELS = ((c3['rnd'], c3['gat'], 'Permuted-graph model', '(a) Same architecture', np.corrcoef(c3['gat'], c3['rnd'])[0, 1]),
          (c3['base'], c3['gat'], 'MASTER', '(b) Different architecture', np.corrcoef(c3['gat'], c3['base'])[0, 1]))
for ax, (x, y, xl, title, r) in zip(axs[:2], PANELS):
    ax.plot([lo, hi], [lo, hi], color=AXIS, lw=0.9, zorder=2)
    ax.scatter(x, y, color=C1, **DOT)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel(xl + ' RankIC'); ax.set_ylabel('Graph model RankIC')
    # 2026-10-11：r 印三位小数（−0.28475 两位印 −0.28，台账 −0.285）；原第二行加长后与右邻面板标题相撞 → 拆成三行
    ax.set_title('%s\nCSI300, 16 seeds\nPearson r = %s' % (title, fmt(r, '%.3f')), loc='left', color=INK, fontsize=7.8, pad=4)
    ax.locator_params(nbins=4)
ax = axs[2]
for x, u in enumerate(('csi300', 'csi800')):
    v = cross[u]; ax.scatter(x + (np.arange(21) - 10) * 0.012, v, color=C1, **DOT)
    ax.plot([x - 0.18, x + 0.18], [v.mean()] * 2, color=INK, lw=1.4, solid_capstyle='round', zorder=4)
    # 2026-10-11：611 天 CSI800 有点落在 0.29–0.31，单行「mean 0.25」的底框伸到 x≈0.97 压住它们 → 改两行，并离均值线稍远
    ax.annotate('mean' + chr(10) + '%.2f' % v.mean(), (x + 0.23, v.mean()), va='center', fontsize=6.8, **LBL)
# 2026-10-11：原长标注「(a) real vs shuffled: …」「(b) GAT vs MASTER: …」占面板约 80% 宽、底框贴住参考线且压住 CSI300 的点
# → 改为短标注放在两簇点右侧的空白处（(a) 在线上方，(b) 在线下方），说明移到面板标题第三行
for yv, col, txt, va, dy in ((sp_m, C3, '(a) ' + fmt(sp_m), 'bottom', 0.03), (sp_p, C2, '(b) ' + fmt(sp_p), 'top', -0.03)):
    ax.axhline(yv, color=col, lw=1.2, zorder=2)
    ax.text(1.85, yv + dy, txt, va=va, ha='right', fontsize=6.5, **LBL)
ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
ax.set_xticks([0, 1], ['CSI300', 'CSI800']); ax.set_xlim(-0.4, 1.9); ax.set_ylim(-0.55, 1.05)
assert max(cross['csi300'].max(), cross['csi800'].max(), sp_m) < 0.95 and min(cross['csi300'].min(), cross['csi800'].min(), sp_p) > -0.45, \
    '图 2(c) 数据超出固定纵轴 (-0.55, 1.05) 的留白，须重定坐标范围'   # 2026-10-11
ax.set_ylabel('Same-seed Spearman correlation'); ax.grid(axis='x', visible=False)
ax.set_title('(c) Across the 7 configurations\nSpearman, 21 pairs per universe\nLines: Spearman for (a) and (b)',
             loc='left', color=INK, fontsize=7.8, pad=4)
fig.savefig('paper/fig_pairing.pdf'); fig.savefig('paper/fig_pairing.png'); plt.close(fig)

# ---------------- 图 3：集成规模与差值 ----------------
fig, ax = plt.subplots(figsize=(3.6, 2.5))
SER = (('csi300', 'rr', C1, 'o', 'Real ' + MINUS + ' shuffled, CSI300'),
       ('csi800', 'rr', C1, 's', 'Real ' + MINUS + ' shuffled, CSI800'),
       ('csi300', 'rb', C2, 'o', 'Real ' + MINUS + ' MASTER, CSI300'),
       ('csi800', 'rb', C2, 's', 'Real ' + MINUS + ' MASTER, CSI800'))
for u, key, col, mk, lab in SER:
    e = E[u][key]
    ax.plot(e.index, e.values, color=col, lw=2, marker=mk, ms=4.5, mec=SURF, mew=0.5, label=lab, solid_capstyle='round', zorder=3)
ax.axhline(0, color=AXIS, lw=0.9, zorder=2)
ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
ax.set_xlabel('Models per ensemble (k)'); ax.set_ylabel('RankIC difference')
ax.legend(frameon=False, fontsize=6.4, loc='lower right', labelcolor=INK2, handlelength=3.2)
ax.set_ylim(0, None)
fig.savefig('paper/fig_ensemble.pdf'); fig.savefig('paper/fig_ensemble.png'); plt.close(fig)
print('写入 paper/fig_matched、fig_pairing、fig_ensemble 的 pdf 与 png，以及 paper/fig_numbers.csv')

# ---------------- 图 4：随机抽 n 个种子的子集均值分布（原「前 n 个种子缩水曲线」已替换，见台账 #37）----------------
NS = (3, 5, 8, 16)
# 2026-10-11：SWA 只有 619 天（台账 #24）→ SWA 与其基线都读 MASTER/ 下的原始 619 天文件，不与 611 天基线相减
_swa = [pd.read_csv('%s/results_B/base_swa_%d.csv' % (R619, s)) for s in range(16)]
base619 = np.array([rd('%s/results_csi300/base_%d.csv' % (R619, s)) for s in range(16)])
chk('#24', 'SWA 运行最终权重 − 619 基线（逐位相同）', np.abs(np.array([float(d.RankIC.iloc[0]) for d in _swa]) - base619).max(), 0, 0)
swa = np.array([float(d.swa_RankIC.iloc[0]) for d in _swa]) - base619
CASES = ((U['csi300']['dp'], C2, 'o', 'Industry GAT ' + MINUS + ' MASTER, CSI300'),
         (swa, C3, '^', 'SWA ' + MINUS + ' final weights, CSI300'),
         (U['csi300']['dm'], C1, 'o', 'Real ' + MINUS + ' shuffled graph, CSI300'),
         (U['csi800']['dm'], C1, 's', 'Real ' + MINUS + ' shuffled graph, CSI800'))
chk('#24', 'SWA n=3 均值（619 天）', swa[:3].mean(), .00177, 5e-6)
chk('#24', 'SWA n=16 均值（619 天）', swa.mean(), .00049, 5e-6)
chk('#25', 'GAT n=5 均值', U['csi300']['dp'][:5].mean(), .00426, 5e-6)
if BAD: raise SystemExit('与台账不符，停止：%s' % BAD)
# 2026-09-17 按审阅意见改：原图用「前 n 个种子」画一条线，受种子排列顺序影响（台账 #37）。
# 现改为穷举 16 个种子里全部 n 子集，画子集均值的分布：细线 5%–95%，粗线 25%–75%，圆点中位数；上方标注子集均值为负的比例。
import itertools
NS = (3, 5, 8, 16)
def subs(d, n):
    return np.array([d[list(c)].mean() for c in itertools.combinations(range(16), n)])
chk('#37', 'CSI300 GAT n=3 子集为负比例', (subs(c3['dp'], 3) < 0).mean(), .202, 5e-4)
chk('#37', 'CSI300 GAT n=8 子集为负比例', (subs(c3['dp'], 8) < 0).mean(), .047, 5e-4)
chk('#37', 'CSI800 GAT n=3 子集为负比例', (subs(c8['dp'], 3) < 0).mean(), .221, 5e-4)   # 2026-10-11 新增
chk('#37', 'CSI800 GAT n=8 子集为负比例', (subs(c8['dp'], 8) < 0).mean(), .050, 5e-4)   # 2026-10-11 新增
chk('#37', 'CSI800 真-随 n=3 子集为负比例', (subs(c8['dm'], 3) < 0).mean(), 0, 0)
# 2026-10-11：611 台账 #37 / #47(d) 已补录（独立复算：r3_subset_spread.py → r3_out/subset_spread_output.txt），
# 原「信息」行恢复为核对；另补 n=5 子集为负比例（图上标注）与四分位距（图上粗线）的核对
_q3 = np.percentile(subs(c3['dp'], 3), [5, 95])
chk('#37', 'CSI300 GAT n=3 子集 5% 分位', _q3[0], -.00347, 5e-6)
chk('#37', 'CSI300 GAT n=3 子集 95% 分位', _q3[1], .00853, 5e-6)
chk('#37', 'CSI300 GAT n=5 子集为负比例', (subs(c3['dp'], 5) < 0).mean(), .145, 5e-4)
chk('#37', 'CSI800 GAT n=5 子集为负比例', (subs(c8['dp'], 5) < 0).mean(), .137, 5e-4)
_iqr = lambda d, n: float(np.subtract(*np.percentile(subs(d, n), [75, 25])))
chk('#47', 'CSI300 GAT n=3 四分位距', _iqr(c3['dp'], 3), .00515, 5e-6)
chk('#47', 'CSI300 GAT n=8 四分位距', _iqr(c3['dp'], 8), .00261, 5e-6)
chk('#47', 'CSI800 GAT n=3 四分位距', _iqr(c8['dp'], 3), .00433, 5e-6)
chk('#47', 'CSI800 GAT n=8 四分位距', _iqr(c8['dp'], 8), .00208, 5e-6)
chk('#47', 'CSI300 真−随 n=3 四分位距', _iqr(c3['dm'], 3), .00110, 5e-6)
chk('#47', 'CSI800 真−随 n=3 四分位距', _iqr(c8['dm'], 3), .00090, 5e-6)
# 2026-10-12 第五轮（SPEC5 第 4 节，复核报告 A7）：面板 (a) 加对齐设计（真实图_si − MASTER，611 天），同样 16 个种子、同样的 n。
# 核对值来自复核底稿 内部复核记录（读 preds/*_daily.csv，独立于本脚本的数据路径）；台账 #76。
_w = lambda d, n: float(np.subtract(*np.percentile(subs(d, n), [95, 5])))   # 子集均值的 5%–95% 区间宽
for _u, _c, _ws in (('CSI300', c3, (.00176, .00127, .00085)), ('CSI800', c8, (.00160, .00116, .00078))):
    for _n, _want in zip((3, 5, 8), _ws):
        chk('#76', '%s 对齐 n=%d 5–95%% 区间宽' % (_u, _n), _w(_c['ds'], _n), _want, 5e-6)
        chk('#76', '%s 对齐 n=%d 子集为负比例' % (_u, _n), (subs(_c['ds'], _n) < 0).mean(), 0, 0)
chk('#76', 'CSI300 普通 n=8 5–95% 区间宽', _w(c3['dp'], 8), .00594, 5e-6)
chk('#76', 'CSI800 普通 n=8 5–95% 区间宽', _w(c8['dp'], 8), .00493, 5e-6)
for _u, _c in (('CSI300', c3), ('CSI800', c8)):   # 信息行（台账 #76 的分位与四分位距出处；不作核对）
    for _key, _nm in (('ds', '对齐'), ('dp', '普通')):
        for _n in (3, 5, 8):
            _v = subs(_c[_key], _n); _q = np.percentile(_v, [5, 25, 50, 75, 95])
            print('  信息 #76 %s %s n=%d：子集 %d 个，为负 %.4f｜5%% %+.5f 25%% %+.5f 中位 %+.5f 75%% %+.5f 95%% %+.5f｜5–95%% 宽 %.5f 四分位距 %.5f' % (
                _u, _nm, _n, len(_v), (_v < 0).mean(), *_q, _q[4] - _q[0], _q[3] - _q[1]))
if BAD: raise SystemExit('与台账不符，停止：%s' % BAD)
# 2026-10-12 第五轮：面板 (a) 为两段（Plain / Aligned，同一纵轴、同一组 n），(b)(c) 各一段；三个面板共用纵轴，宽度可直接比较
PAN = (('(a) Graph model ' + MINUS + ' MASTER', C2, '\ncircle CSI300, square CSI800',
        (('Plain', ((c3['dp'], 'CSI300'), (c8['dp'], 'CSI800'))), ('Aligned', ((c3['ds'], 'CSI300'), (c8['ds'], 'CSI800'))))),
       ('(b) SWA ' + MINUS + ' final weights', C3, '\nCSI300 only, 619 test days',   # 2026-10-11：SWA 面板为 619 天（#24）
        ((None, ((swa, 'CSI300'),)),)),
       ('(c) Real ' + MINUS + ' permuted graph', C1, '\ncircle CSI300, square CSI800',
        ((None, ((c3['dm'], 'CSI300'), (c8['dm'], 'CSI800'))),)))
GAP = 1.0    # 面板 (a) 两段之间多留的 x 距离
SPAN = len(NS) - 1 + GAP
# 面板 (a) 放宽（宽度比 2.55），否则「20/22%」「15/14%」两个标注相碰；wspace 0.17 让 (b)(c) 标题之间留出空隙
fig, axs = plt.subplots(1, 3, figsize=(7.9, 2.85), sharey=True, gridspec_kw=dict(width_ratios=[2.55, 1, 1], wspace=0.17))
YLO, YHI, YTXT = -0.0045, 0.0121, 0.0097   # 2026-10-11：611 天最低 5% 分位 −0.00347（619 为 −0.00423）→ 下限由 −0.0062 收到 −0.0045
#                                            2026-10-12：上限 0.0108 → 0.0121，给面板 (a) 顶部的段名（Plain / Aligned）留位
EXT = []
for ax, (title, col, sub, blocks) in zip(axs, PAN):
    for b, (bname, series) in enumerate(blocks):
        x0 = b * SPAN
        negs = {n: [] for n in NS}
        for j, (d, lab) in enumerate(series):
            off = (j - (len(series) - 1) / 2) * 0.3
            mk, ms = ('o', 24) if lab == 'CSI300' else ('s', 22)
            for i, n in enumerate(NS):
                v = subs(d, n) if n < 16 else np.array([d.mean()])
                p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
                EXT += [p5, p95]
                x = x0 + i + off
                ax.plot([x, x], [p5, p95], color=col, lw=1, solid_capstyle='round', zorder=2)
                ax.plot([x, x], [p25, p75], color=col, lw=4, solid_capstyle='round', zorder=3)
                ax.scatter([x], [p50], color=INK if n < 16 else col, marker=mk, s=ms, linewidths=0.8, edgecolors=SURF, zorder=4)
                negs[n].append(round(100 * (v < 0).mean()))
        for i, n in enumerate(NS[:-1]):   # 每个 n 一个标注；两个池用斜杠分开（CSI300/CSI800）
            ax.text(x0 + i, YTXT, '/'.join('%d' % q for q in negs[n]) + '%', ha='center', va='bottom', fontsize=6.3, color=INK2)
        if bname:   # 段名放在面板顶部、该段四组的正中
            ax.text(x0 + (len(NS) - 1) / 2, 0.985, bname, transform=ax.get_xaxis_transform(), ha='center', va='top',
                    fontsize=7.6, color=INK)
    if len(blocks) > 1:
        ax.axvline(len(NS) - 1 + GAP / 2, color=AXIS, lw=0.7, zorder=1)   # 两段之间的分隔线
    ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
    ticks = [b * SPAN + i for b in range(len(blocks)) for i in range(len(NS))]
    ax.set_xticks(ticks, [str(n) for n in NS] * len(blocks)); ax.set_xlim(-0.6, ticks[-1] + 0.6)
    ax.set_xlabel('Seeds drawn ($n$ of 16)'); ax.grid(axis='x', visible=False)
    ax.set_title(title + sub, loc='left', color=INK, fontsize=7.8, pad=4)
fig.text(0.5, -0.11, 'Numbers above each group: share of subsets whose mean difference is below zero (CSI300/CSI800).\n'
         'Thin line 5' + chr(8211) + '95%, thick line 25' + chr(8211) + '75%, marker median; n = 16 uses all seeds. '
         'In (a) both designs use the same seeds.',
         ha='center', fontsize=6.5, color=INK2)
axs[0].set_ylabel('Mean RankIC difference over the subset')
assert min(EXT) > YLO + 0.0005 and max(EXT) < YTXT - 0.0005, ('图 3 数据超出固定纵轴或碰到顶部标注', min(EXT), max(EXT))   # 2026-10-11
axs[0].set_ylim(YLO, YHI)
fig.savefig('paper/fig_subsample.pdf'); fig.savefig('paper/fig_subsample.png'); plt.close(fig)

# ---------------- 图 5：函数多样性（从保存的预测独立重算）----------------
z = np.load('ens_compare_preds.npz'); lab_, cut_ = z['labels'], z['cut']
dys = list(zip(cut_[:-1], cut_[1:]))
assert len(dys) == 611 and cut_[0] == 0 and cut_[-1] == len(lab_), ('图 5 不是 611 天', len(dys))   # 2026-10-11
LRK = [(lambda y: (~np.isnan(y), stats.rankdata(y[~np.isnan(y)])))(lab_[a:b]) for a, b in dys]
def ric_(p):
    return float(np.mean([np.corrcoef(stats.rankdata(p[a:b][v]), ly)[0, 1] for (a, b), (v, ly) in zip(dys, LRK)]))
P = z['base']
vs_label = np.array([ric_(P[s]) for s in range(16)])
pair = [float(np.mean([stats.spearmanr(P[i][a:b], P[j][a:b])[0] for a, b in dys]))
        for i in range(16) for j in range(i + 1, 16)]
chk('#11', '两两预测秩相关均值', float(np.mean(pair)), .7247, 5e-4)   # 2026-10-11：611 台账精确值
chk('#11', '两两相关最小', min(pair), .5294, 5e-4)
chk('#11', '两两相关最大', max(pair), .8016, 5e-4)
chk('#10', '单模型 RankIC 均值', vs_label.mean(), .06936, 5e-6)
if BAD: raise SystemExit('与台账不符，停止：%s' % BAD)
fig, ax = plt.subplots(figsize=(3.4, 2.4))
for x, v, col, lab in ((0, np.array(pair), C1, 'Between two models\n(120 pairs)'), (1, vs_label, C2, 'Model vs. true label\n(16 models)')):
    ax.scatter(x + (np.arange(len(v)) - len(v) / 2) * (0.5 / len(v)), v, color=col, **DOT)
    ax.plot([x - 0.18, x + 0.18], [v.mean()] * 2, color=INK, lw=1.4, solid_capstyle='round', zorder=4)
    ax.annotate('mean %.3f' % v.mean(), (x + 0.32, v.mean()), va='center', fontsize=6.8, **LBL)   # 2026-10-11：原 x+0.22 压住抖动到 ±0.25 的点
ax.set_xticks([0, 1], ['Model vs. model' + chr(10) + '(120 pairs)', 'Model vs. label' + chr(10) + '(16 models)'])
ax.set_xlim(-0.4, 1.9); ax.set_ylim(0, 1)   # 2026-10-11：右界 1.75 → 1.9，给右移的标注留位
ax.set_ylabel('Spearman correlation of daily scores'); ax.grid(axis='x', visible=False)
ax.set_title('CSI300, MASTER, 16 seeds', loc='left', color=INK, fontsize=7.8, pad=4)
fig.savefig('paper/fig_diversity.pdf'); fig.savefig('paper/fig_diversity.png'); plt.close(fig)

# ---------------- 图 6：集成曲线（RankIC 随集成模型数）----------------
fig, ax = plt.subplots(figsize=(3.4, 2.9))
for u, mk in (('csi300', 'o'), ('csi800', 's')):
    g = ENS[u].groupby('k')
    for grp, col, nm in (('base', C1, 'MASTER'), ('real', C2, 'Real-graph GAT')):
        e = g[grp].mean()
        ax.plot(e.index, e.values, color=col, lw=2, marker=mk, ms=4.5, mec=SURF, mew=0.5,
                label='%s, %s' % (nm, u.upper()), solid_capstyle='round', zorder=3)
chk('#10', 'CSI300 集成 k=1', ENS['csi300'].groupby('k').base.mean().loc[1], .06936, 5e-6)
chk('#10', 'CSI300 集成 k=16', ENS['csi300'].groupby('k').base.mean().loc[16], .07815, 5e-6)
if BAD: raise SystemExit('与台账不符，停止：%s' % BAD)
ax.set_xscale('log', base=2); ax.set_xticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
ax.set_xlabel('Models per ensemble (k)'); ax.set_ylabel('Test RankIC')
ax.legend(frameon=False, fontsize=6.3, ncol=2, loc='upper center', bbox_to_anchor=(0.5, -0.28), labelcolor=INK2, handlelength=3.0)   # 放到图下方，避免压住 CSI800 两条线
fig.savefig('paper/fig_ensemble_curve.pdf'); fig.savefig('paper/fig_ensemble_curve.png'); plt.close(fig)
print('另写入 paper/fig_subsample、fig_diversity、fig_ensemble_curve 的 pdf 与 png')

