"""CPU replay from saved scores. Run python analysis/reproduce.py from the package root."""
import os
import re
import sys
import subprocess
import itertools
import math
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

import a1_decompose_paper as a1
import variance_components as vc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vit_cifar10"))
import analyze_b2 as b2

OUT = ROOT / "recomputed"
POOLS = ("csi300", "csi800")
CONFIGS = "gru158 gru221 lstm158 lstm221 transformer158 transformer221 base".split()
cells = []


def check(table, first, values, skip, label):
    """Compare numeric cells against final TeX at each cell's display precision."""
    text = (ROOT / "tables" / (table + ".tex")).read_text(encoding="utf8")
    row = text.splitlines()[first - 1]
    s = "&".join(row.split("&")[skip:]).replace("--", " ").replace("$-$", "-").replace("$", "")
    s = re.sub(r"\\times10\^\{(-?\d+)\}", r"e\1", s)
    numbers = re.findall(r"[-+]?\d+(?:\.\d+)?(?:e-?\d+)?", s)
    if len(numbers) != len(values):
        raise ValueError((table, first, numbers, values))
    for i, (token, x) in enumerate(zip(numbers, values), 1):
        mant, _, exp = token.partition("e")
        precision = int(exp or 0) - len(mant.partition(".")[2])
        tol = 0 if "." not in mant and not exp else .500001 * 10 ** precision
        if not abs(float(token) - x) <= tol:
            raise ValueError((table, first, label, token, x))
        cells.append((table, first, label, i, token, x))


@lru_cache(None)
def panel(pool, tag):
    if tag in ("graph_gat_init_si", "graph_gat_stream_si"):
        paths = [ROOT / "results_SPLIT300" / f"{tag}_{s}_daily.csv" for s in range(16)]
        d = pd.concat([pd.read_csv(f) for f in paths])
        d = d.loc[d.date.between(a1.START, a1.END)]
        if not d.tag.eq(tag).all():
            raise ValueError(tag)
        frame = d.pivot(index="date", columns="seed", values="RIC").sort_index()
        if list(frame.columns) != list(range(16)):
            raise ValueError(tag)
        dates, values = pd.to_datetime(frame.index), frame.to_numpy()
    else:
        dates, scores = a1.read_arm(pool, tag)
        values = scores[:, :, 0]
    if not dates.equals(calendar) or not np.isfinite(values).all():
        raise ValueError((pool, tag))
    return values


def arm(pool, tag):
    return panel(pool, tag).mean(axis=0)


def sd(x):
    return x.std(ddof=1)


def tp(x):
    return b2.t_two_sided(x.mean() * 4 / sd(x), 15)


def signed_rank(x):
    # Exact distribution of positive rank sums for 16 distinct, nonzero magnitudes.
    if len(set(abs(x))) != 16 or not np.all(x):
        raise ValueError("Ties or zeros require a different signed-rank calculation")
    w = sum(i for i, v in enumerate(x[np.argsort(abs(x))], 1) if v > 0)
    freq = np.array([1])
    for rank in range(1, 17):
        freq = np.convolve(freq, np.r_[1, np.zeros(rank-1), 1])
    return min(1., 2 * freq[:min(w, 136-w)+1].sum() / 65536)


def n80(x, delta=.002):
    # Rescale both SD and effect to the B2 integration routine's units.
    # The appendix uses a minimum of three. All budget estimates also exceed two.
    return b2.required_n(sd(x) * b2.DELTA / delta)


def sdc(x):
    # Invert the chi-square(15) CDF by recurrence from shape 1/2.
    def quantile(p):
        lo, hi = 0., 100.
        for _ in range(60):
            mid = (lo+hi)/2
            z = mid/2
            cdf = math.erf(math.sqrt(z)) - sum(
                math.exp(a*math.log(z)-z-math.lgamma(a+1)) for a in np.arange(.5, 7, 1))
            if cdf < p:
                lo = mid
            else:
                hi = mid
        return mid
    d = sd(x)*1000
    return [d, d*math.sqrt(15/quantile(.975)), d*math.sqrt(15/quantile(.025))]


def ratio(r):
    return [r[k] for k in ("var_ratio", "var_lo", "var_hi")]


def budget():
    records, bb = [], []
    blocks = [("Industry graph", "base", "graph_gat"), ("Capacity (MASTER)", "base", "base_ffn"),
              ("Capacity (GRU)", "gru221", "gru221_ffn"),
              ("Capacity (Transformer)", "transformer221", "transformer221_ffn")]
    for i, (name, base, ext) in enumerate(blocks):
        for j, pool in enumerate(POOLS):
            b, p, a = [arm(pool, k) for k in (base, ext, ext+"_si")]
            x, y = p-b, a-b
            pm = b2.pitman_morgan(x, y)
            vals = [sd(x), sd(y), *ratio(pm), n80(x), n80(y)]
            # 2026-12-15: projections at the chi-square 95% endpoints of each paired SD (sdc, units 1e-3)
            ends = [b2.required_n(e / 1000 * b2.DELTA / .002) for z in (x, y) for e in sdc(z)[1:]]
            records.append([pool, name, *vals, *ends])
            check("table_budget", 23+3*i+j, [1000*sd(x), 1000*sd(y), *vals[2:5], vals[5], *ends[:2],
                                             vals[6], *ends[2:]], 2, pool+" "+name)
            if i >= 2:
                bb.append(dict(pm, line=13+3*j+i-2, block=pool+" "+name, x=x, y=y,
                               rp=b2.correlation(b,p), ra=b2.correlation(b,a)))
    b2.holm(bb)
    for z in bb:
        check("table_backbone", z["line"], [*sdc(z["x"]), *sdc(z["y"]), z["rp"], z["ra"],
              *ratio(z), z["p_holm"], n80(z["x"]), n80(z["y"])], 2, z["block"])
    ref = pd.read_csv(ROOT / "analysis/c03_budget.csv")
    df = pd.DataFrame(records, columns=ref.columns)
    pd.testing.assert_frame_equal(df, ref, check_exact=False, atol=1e-12, rtol=1e-10)
    df.to_csv(OUT / "c03_budget.csv", index=False)
    # Keep the manuscript's layout and labels, rebuilding all numeric columns.
    template = (ROOT/"tables/table_budget.tex").read_text(encoding="utf8")
    lines = template.splitlines()
    for i,r in enumerate(df.itertuples()):
        pos = 22+3*(i//2)+i%2
        labels = lines[pos].split(" & ")[:2]
        lines[pos] = " & ".join([*labels, f"{1000*r.sd_plain:.2f}", f"{1000*r.sd_aligned:.2f}",
                                f"{r.vr:.1f} [{r.lo:.1f}, {r.hi:.1f}]",
                                f"{r.n_plain} ({r.n_plain_lo}--{r.n_plain_hi})",
                                f"{r.n_aligned} ({r.n_aligned_lo}--{r.n_aligned_hi})"]) + r" \\"
    tex = "\n".join(lines)+"\n"
    if tex.strip() != template.strip():
        raise ValueError("Budget display changed")
    (OUT/"table_budget.tex").write_text(tex, encoding="utf8")


def spectrum():
    for i, tag in enumerate(CONFIGS):
        vals = []
        for pool in POOLS:
            x = arm(pool, tag)
            vals.extend([x.mean(), sd(x)])
        check("tables", 10+i, vals, 2, tag)
    for i, delta in enumerate((.002,.004,.006,.010)):
        vals = []
        for pool in POOLS:
            ns = [n80(arm(pool,a)-arm(pool,b), delta) for a,b in itertools.combinations(CONFIGS,2)]
            vals.extend([np.median(ns), min(ns), max(ns)])
        g, r, a, b = [arm("csi300", k) for k in ("graph_gat","graph_gat_rand","graph_gat_si","base")]
        check("tables", 33+i, vals+[n80(x,delta) for x in (g-r,a-b,g-b)], 1, str(delta))


def main_pairs():
    plain, rand, fixed = "graph_gat", "graph_gat_rand", "graph_gat_fixed_si"
    comparisons = [(plain,"base"),("base_ffn","base"),(plain,rand),(plain,rand+"1"),
                   (plain,rand+"2"),("base_dm","base"),(plain+"_si","base"),(rand+"_si","base"),
                   ("base_ffn_si","base"),("base_ind_si","base"),(fixed,"base"),(fixed,rand+"_si")]
    family = []
    for i, (ext, base) in enumerate(comparisons):
        vals = []
        for pool in POOLS:
            a, b = arm(pool,ext), arm(pool,base)
            x = a-b
            vals.extend([x.mean()*1000, sd(x)*1000, b2.correlation(a,b), (x>0).sum(), tp(x), signed_rank(x)])
            if i in (2,6,7):
                family.append(dict(pool=pool, extension=ext, baseline=base, p_pm=tp(x)))
        # 2026-12-15: six control rows moved from table_main to table_controls (Supplementary Material 1)
        where = [("table_main",12),("table_main",13),("table_main",15),("table_controls",12),
                 ("table_controls",13),("table_controls",15),("table_main",17),("table_main",18),
                 ("table_main",19),("table_controls",17),("table_controls",18),("table_controls",19)][i]
        check(where[0], where[1], vals, 2, ext+" vs "+base)
    # This family uses paired t probabilities as input to the same step-down algorithm.
    b2.holm(family)
    pd.DataFrame(family).rename(columns={"p_pm":"p_t"}).to_csv(OUT/"main_holm.csv",index=False)


def split():
    base = arm("csi300","base")
    diff = []
    for i, tag in enumerate(("graph_gat","graph_gat_init_si","graph_gat_stream_si","graph_gat_si")):
        x = arm("csi300",tag)
        diff.append(x-base)
        check("table_split",14+i,[*sdc(x-base),b2.correlation(x,base)],3,tag)
    idx = np.random.default_rng(20261013).integers(0,16,(5000,16))
    pairs = [(0,1),(0,2),(1,3),(2,3),(0,3)]
    stats = [b2.pitman_morgan(diff[i],diff[j]) for i,j in pairs]
    b2.holm(stats[:4])
    for k, ((i,j), pm) in enumerate(zip(pairs,stats)):
        boot = diff[i][idx].var(1,ddof=1) / diff[j][idx].var(1,ddof=1)
        p = [pm["p_holm"]] if k<4 else []
        check("table_split",[29,30,31,32,34][k],[*ratio(pm),*p,*np.quantile(boot,[.025,.975])],2,"ABCDR"[k])


def appendix():
    persistence = pd.read_csv(ROOT/"r3_out/industry_06c_persistence.csv")
    means = persistence.groupby(["split","universe","lag"])[["real","fixed","daily"]].mean()
    for i, period in enumerate(["train","test611"]):
        for j, kind in enumerate(["real","fixed","daily"]):
            check("table_fixed",16+4*i+j,[means.loc[(period,p,l),kind] for p in POOLS for l in (1,21,252)],
                  2,period+" "+kind)
    metrics = pd.read_csv(ROOT/"w611/robust_metrics.csv")
    years = pd.read_csv(ROOT/"w611/annual_returns.csv").pivot(index=["universe","year","seed"], columns="group",values="ann").sort_index()
    for i,pool in enumerate(POOLS):
        for j,group in enumerate(("base","real","rand","real_si","rand_si")):
            d = metrics.loc[(metrics.universe==pool)&(metrics.group==group)]
            if sorted(d.seed)!=list(range(16)):
                raise ValueError(group)
            vals = d[["ann","shp","dd","tv","net10","net20"]].mean().to_numpy()*[100,1,100,100,100,100]
            check("table_portfolio",13+7*i+j,vals,1,pool+" "+group)
        for j,year in enumerate((2020,2021,2022)):
            annual = (panel(pool,"graph_gat_si")-panel(pool,"base"))[calendar.year==year]
            x = annual.mean(axis=0)
            r = years.loc[(pool,year)]
            db = (r.real_si-r.base).to_numpy()
            check("table_subperiod",14+4*i+j,[len(annual),x.mean()*1000,tp(x),100*db.mean(),tp(db)],
                  2,f"{pool} {year}")
    survey = pd.read_csv(ROOT/"analysis/survey.csv")
    tex = (ROOT/"tables/table_seeds.tex").read_text(encoding="utf8").splitlines()
    if len(survey)!=25 or survey.citation_key.nunique()!=25:
        raise ValueError("Survey count")
    for r in survey.itertuples():
        line = tex[r.source_line-1]
        if r.citation_key not in line or " & ".join((r.runs_tex,r.spread_tex,r.test_tex)) not in line:
            raise ValueError(r.citation_key)
    survey.groupby("run_group").size().to_csv(OUT/"survey_counts.csv",header=["studies"])


def daily():
    # Recompute rejection rates and seed intervals from the saved pairwise tests.
    d = pd.read_csv(ROOT/"r3_out/table7_pairs.csv")
    idx = np.random.default_rng(20261010).integers(0,16,(10000,16))
    i,j = np.triu_indices(16,1)
    a,b = idx[:,i],idx[:,j]
    denom = (a!=b).sum(axis=1)
    for k, col in enumerate(("p_t","p_w","p_dm","size10","size20","p_boot10","p_boot20")):
        vals = []
        for pool,metric in itertools.product(POOLS,("IC","RIC")):
            g = d.loc[(d.universe==pool)&(d.metric==metric)]
            if len(g)!=840:
                raise ValueError((pool,metric))
            if col.startswith("size"):
                vals.append(g[col].mean()*100)
                continue
            kernel = np.zeros((16,16))
            np.add.at(kernel,(g.a.to_numpy(),g.b.to_numpy()),(g[col]<.05).to_numpy()/7)
            draws = (kernel+kernel.T)[a,b].sum(axis=1)/denom
            vals.extend([100*(g[col]<.05).mean(),*np.quantile(100*draws,[.025,.975])])
        check("table_daily", [13,14,15,17,18,19,20][k], vals, 1, col)


def december():
    os.environ["A1_SKIP_FIGURE"]="1"
    a1.OUT=OUT/"a1_out"
    a1.OUT.mkdir(exist_ok=True)
    a1.main()
    vc.OUT,vc.A1_TABLE=OUT,a1.OUT/"main_table.csv"
    vc.main()
    subprocess.run([sys.executable,str(ROOT/"analysis/c02_make_table_days.py"),str(vc.A1_TABLE),
                    str(OUT/"table_days.tex")],check=True,stdout=subprocess.DEVNULL)
    b2.ROOT=OUT
    b2.main()
    for name in ["table_days.tex","table_vit.tex"]:
        if (OUT/name).read_text(encoding="utf8").strip() != (ROOT/"tables"/name).read_text(encoding="utf8").strip():
            raise ValueError(name)
    for name in ("a1_out/main_table.csv","a1_out/sensitivity.csv","a1_out/ic_summary.csv",
                 "vc_main.csv","vc_sensitivity.csv","b2_summary.csv"):
        ref = ROOT/("vit_cifar10" if name.startswith("b2") else "analysis")/name
        pd.testing.assert_frame_equal(pd.read_csv(OUT/name),pd.read_csv(ref),
                                      check_exact=False,rtol=1e-9,atol=1e-13)


def learning_rate():
    """Pre-specified learning-rate experiment: rebuild table_lr.tex from lr_r16/per_run.csv."""
    subprocess.run([sys.executable,str(ROOT/"lr_r16/lr_tables.py"),str(OUT)],check=True,stdout=subprocess.DEVNULL)
    if (OUT/"table_lr.tex").read_text(encoding="utf8").strip() != (ROOT/"tables"/"table_lr.tex").read_text(encoding="utf8").strip():
        raise ValueError("table_lr.tex")


def forecast():
    """Pre-specified forecasting experiment: rebuild table_forecast.tex from forecast_r18/per_run.csv."""
    subprocess.run([sys.executable,str(ROOT/"forecast_r18/r18_tables.py"),str(OUT)],check=True,stdout=subprocess.DEVNULL)
    if (OUT/"table_forecast.tex").read_text(encoding="utf8").strip() != (ROOT/"tables"/"table_forecast.tex").read_text(encoding="utf8").strip():
        raise ValueError("table_forecast.tex")


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    calendar = a1.read_arm("csi300","base")[0]
    for step in (budget, spectrum, main_pairs, split, appendix, daily, december, learning_rate, forecast):
        step()
        print(step.__name__, "OK", flush=True)
    pd.DataFrame(cells,columns=["table","tex_line","row","number_in_row","display","recomputed"]).to_csv(
        OUT/"cells.csv",index=False)
    print(len(cells),"numeric entries checked, plus A1, ViT, learning-rate and forecasting TeX and 25 survey rows.")
    import trace_numbers
    trace_numbers.build()
