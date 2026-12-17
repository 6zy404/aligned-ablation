# Build table_days.tex for the paper from the pre-specified A1 output (main_table.csv)
import pandas as pd, sys
src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(src)
rows = [("graph_gat","base","Industry graph $-$ MASTER","Plain"),
        ("graph_gat_si","base","","Aligned"),
        ("graph_gat","graph_gat_rand","Real $-$ permuted graph","Matched"),
        ("graph_gat_rand_si","base","Permuted graph $-$ MASTER","Aligned"),
        ("base_ffn","base","Capacity branch $-$ MASTER","Plain"),
        ("base_ffn_si","base","","Aligned"),
        ("gru221_ffn","gru221","Capacity branch $-$ GRU","Plain"),
        ("gru221_ffn_si","gru221","","Aligned"),
        ("transformer221_ffn","transformer221","Capacity branch $-$ Transformer","Plain"),
        ("transformer221_ffn_si","transformer221","","Aligned")]
f = lambda x: f"{x*1000:+.2f}".replace("+-","$-$").replace("-","$-$") if x < 0 else f"{x*1000:+.2f}"
g = lambda x: f"{x*1000:.2f}"
def cell(pool, ext, base):
    r = d[(d.pool==pool)&(d.extension==ext)&(d.baseline==base)].iloc[0]
    lo = f"{r.CI_joint_lo*1000:.2f}".replace("-","$-$"); hi = f"{r.CI_joint_hi*1000:.2f}".replace("-","$-$")
    m = f"{r['mean']*1000:.2f}".replace("-","$-$")
    return [m, g(r.SE_seed), g(r.SE_time_block20), f"{100*r.seed_share:.0f}", f"[{lo}, {hi}]"]
lines = []
for i,(ext,base,name,des) in enumerate(rows):
    if name and i: lines.append(r"\addlinespace")
    lines.append(" & ".join([name, des] + cell("csi300",ext,base) + [""] + cell("csi800",ext,base)) + r" \\")
tex = r"""\begin{table*}[t]
\centering
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\caption{Seed-level and day-level uncertainty of the mean paired RankIC difference (16 seeds per arm, 611 days; units of $10^{-3}$). $\Delta$: mean difference. SE$_{\text{seed}}$: standard deviation of the per-seed differences over $\sqrt{16}$. SE$_{\text{day}}$: standard error over days, from a circular block bootstrap of the seed-averaged daily differences (20-day blocks). Seed\,\% reports $\text{SE}_{\text{seed}}^2/(\text{SE}_{\text{seed}}^2+\text{SE}_{\text{day}}^2)$ as a percentage. This descriptive ratio uses two variances that share an interaction term. Joint 95\% CI: percentile interval from resampling seeds and 20-day blocks together (10{,}000 resamples). An exploratory graph calculation preceded the expanded plan. The file
\texttt{sensitivity.csv} in the replication package reports sensitivity of the day-only SE to block length
and Newey--West lag, together with quarterly and annual summaries.}
\label{tab:days}
\resizebox{\linewidth}{!}{\begin{tabular}{llrrrrlcrrrrl}
\toprule
& & \multicolumn{5}{c}{CSI300} & & \multicolumn{5}{c}{CSI800} \\ \cmidrule(lr){3-7}\cmidrule(lr){9-13}
Comparison & Design & $\Delta$ & SE$_{\text{seed}}$ & SE$_{\text{day}}$ & Seed\,\% & Joint 95\% CI & & $\Delta$ & SE$_{\text{seed}}$ & SE$_{\text{day}}$ & Seed\,\% & Joint 95\% CI \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}}
\end{table*}
"""
open(out,"w",encoding="utf-8").write(tex)
print(tex)
