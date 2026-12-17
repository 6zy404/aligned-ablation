"""Generate a review index from the CPU replay. Line numbers are one-based, including CSV headers."""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/"recomputed"


def records(path):
    with (OUT/path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def build():
    rows = []
    replay = "python analysis/reproduce.py"
    def add(group, location, item, value, source, rule, generator=""):
        rows.append([group,location,item,value,source,replay,generator,rule])

    budget = records("c03_budget.csv")
    c03 = "python analysis/c03_budget_table.py"
    a1 = "python analysis/a1_decompose_paper.py"
    vc = "python analysis/variance_components.py"
    b2 = "python vit_cifar10/analyze_b2.py"
    src = "analysis/c03_budget.csv"
    for i,r in enumerate(budget):
        for field in list(r)[2:]:
            scale = 1000 if field.startswith("sd") else 1
            digits = 2 if scale==1000 else 0 if field.startswith("n_") else 1
            add("budget",f"table_budget.tex:{22+3*(i//2)+i%2}",f"{r['module']} {r['pool']} {field}",
                f"{float(r[field])*scale:.{digits}f}",f"{src}:{i+2}",
                f"{field} x {scale}, {digits} decimals", c03)
    for field, claim in [("vr","variance ratio"),("lo","lower 95% bound"),("n_aligned","aligned seeds per arm"),
                         ("n_plain","plain seeds per arm")]:
        v = [float(r[field]) for r in budget]
        add("abstract","main.tex (abstract) / sec_results.tex (sec:precision, first paragraph)",claim,
            f"{min(v):.0f}–{max(v):.0f}",src+":2-9",f"min and max of {field}, rounded to integers",c03)
    for k,v in [("trading days",611),("seeds per arm",16),("SD multiplier",1000),("pointwise CI (%)",95),
                ("target RankIC",0.002),("power",0.8),("two-sided alpha",0.05),("other backbone features",221)]:
        add("budget design","table_budget.tex:5-14",k,v,
            "analysis/c03_budget_table.py:8-46 / analysis/a1_decompose_paper.py:16-34",
            "Design or reporting convention. See table caption and input tags.",c03)
    source = "analysis/a1_out/main_table.csv"
    days = records("a1_out/main_table.csv")
    lines = [14,15,19,21,22,17,24,25,27,28]
    for i,r in enumerate(days):
        label = f"{r['pool']} {r['extension']} vs {r['baseline']}"
        for k in ("mean","SE_seed","SE_time_block20","seed_share","CI_joint_lo","CI_joint_hi"):
            scale,n = (100,0) if k=="seed_share" else (1000,2)
            add("days",f"table_days.tex:{lines[i//2]}",label+" "+k,f"{float(r[k])*scale:.{n}f}",
                f"{source}:{i+2}",f"{k} x {scale}, {n} decimals",a1)
    se, widths, ends = [], [], []
    for i in (6,7,12,13,16,17):
        p,a = days[i],days[i+2]
        def width(r):
            return float(r["CI_joint_hi"])-float(r["CI_joint_lo"])
        se.append(float(p["SE_joint"])/float(a["SE_joint"]))
        widths.append(width(p)/width(a))
        ends.extend(abs(float(a[k])) for k in ("CI_joint_lo","CI_joint_hi"))
        label = a["pool"]+" "+a["baseline"]
        for x,rule,place,n in [(se[-1],"SE_joint","sec_results.tex (sec:bounds)",1),
                               (widths[-1],"CI_joint_hi - CI_joint_lo","sec_intro.tex (paragraph 'Precise training-level comparisons')",4)]:
            add("capacity",place,label+" "+rule,f"{x:.{n}f}",f"{source}:{i+2},{i+4}",
                "ordinary / aligned using "+rule,a1)
    for x,desc,line in [(widths,"joint interval width","sec_intro.tex (paragraph 'Precise training-level comparisons')"),(se,"joint SE","sec_results.tex (sec:bounds)")]:
        add("capacity",line,desc+" ratio range",f"{min(x):.0f}–{max(x):.0f}",source+":8-11,14-21",
            f"min and max over six capacity contrasts, {min(x):.6f} to {max(x):.6f}",a1)
    add("capacity","sec_intro.tex (paragraph 'Precise training-level comparisons') / sec_results.tex (sec:bounds)","aligned joint endpoint bound",
        f"{max(ends):.4f}",source+":10-11,16-17,20-21",
        f"max absolute endpoint = {max(ends):.12f} (CSI300 GRU). Descriptive, no equivalence margin.",a1)
    for i,r in enumerate(records("vc_main.csv")):
        if r["id"]!="2":
            continue
        now,floor = float(r["SE_total_now"]),float(r["SE_day_inf"])
        for k,v in [("SE_total_now",f"{now:.5f}"),("SE_day_inf",f"{floor:.5f}"),
                    ("SE reduction at lag 20",f"{100*(1-floor/now):.4f}% (<2%)")]:
            add("variance components","sec_results.tex (sec:days) / sec_intro.tex (paragraph 'Precise training-level comparisons')",r["pool"]+" "+k,v,
                f"analysis/vc_main.csv:{i+2}","aligned graph, 100 x (1 - SE_day_inf / SE_total_now) for percent reduction",vc)
    drops = [100*(1-float(r["SE_day_inf"])/float(r["SE_total_now"]))
             for r in records("vc_sensitivity.csv") if r["id"]=="2"]
    add("variance components","sec_appendix_setup.tex (app:days)","lag sensitivity",
        f"{min(drops):.1f}–{max(drops):.1f}%","analysis/vc_sensitivity.csv:10-17",
        "id 2, same percent reduction over lags 5, 10, 40, 60",vc)
    vit = records("b2_summary.csv")
    for i,r in enumerate(vit):
        fields = ("mean_pp","mean_lo_pp","mean_hi_pp","sd_pp","r_acc","n80_delta_0_2_pp") if i<4 else (
            "var_ratio","var_lo","var_hi","p_pm","p_holm","reading")
        for k in fields:
            if not r[k]:
                continue
            value = r[k]
            if k.startswith("p_"):
                value = f"{float(value):.3g}"
            elif k not in ("reading","n80_delta_0_2_pp"):
                value = format(float(value),"+.3f" if k in ("mean_pp","r_acc") else ".3f")
            add("ViT",f"table_vit.tex:{[12,13,14,15,28,29,30,31,33][i]}",
                (r["arm"] or r["numerator"]+"/"+r["denominator"])+" "+k,value,
                f"vit_cifar10/b2_summary.csv:{i+2}",k+" from 5 arms x 16 JSON runs",b2)
    for k,v in [("seeds per arm",16),("CI (%)",95),("target pp",0.2),("power",0.8),("two-sided alpha",0.05)]:
        add("ViT design","table_vit.tex:4",k,v,"vit_cifar10/b2.py:10-14 / vit_cifar10/analyze_b2.py:11-84",
            "Design setting, see B2 plan",b2)
    for r in records("main_holm.csv"):
        add("Holm","table_main.tex:5",r["pool"]+" "+r["extension"]+" vs "+r["baseline"],
            f"{float(r['p_holm']):.2g}","preds/*_daily.csv","Six paired t tests, see recomputed/main_holm.csv")
    lrgen = "python lr_r16/lr_tables.py"
    for i,r in enumerate(records("lr_summary.csv")):
        for k in ("mean_B","r_P","r_A","r_A_lo","r_A_hi","VR","VR_lo","VR_hi"):
            add("learning rate","table_lr.tex / sec_results.tex (Learning rate and coupling) / sec_appendix.tex (app:lr)",
                f"{r['task']} {r['metric']} lr {r['lr']} [{r['source']}] {k}",f"{float(r[k]):.6g}",
                "lr_r16/per_run.csv",f"recomputed/lr_summary.csv:{i+2}; 16 seeds x 3 arms",lrgen)
    for i,r in enumerate(records("lr_tests.csv")):
        for k in ("r_hi","r_lo","z_diff","z_lo","z_hi","p_holm","supported"):
            value = r[k] if k=="supported" else f"{float(r[k]):.3g}"
            add("learning rate","table_lr.tex / sec_results.tex / sec_appendix.tex (619-day sensitivity)",
                f"{r['test']} {r['family']} {k}",value,"lr_r16/per_run.csv",
                f"recomputed/lr_tests.csv:{i+2}; Fisher z difference, Holm over H1 and H2 within family",lrgen)
    fcgen = "python forecast_r18/r18_tables.py"
    for i,r in enumerate(records("forecast_summary.csv")):
        for k in ("B_MSE","B_SD","r_P","r_A","VR","VR_lo95","VR_hi95","p_Holm",
                  "P_planning_n80_delta_1pct","A_planning_n80_delta_1pct","P_minus_B_mean","A_minus_B_mean"):
            add("forecasting","table_forecast.tex / sec_results.tex (sec:forecast) / sec_appendix.tex (app:forecast)",
                f"{r['dataset']} {k}",f"{float(r[k]):.6g}","forecast_r18/per_run.csv",
                f"recomputed/forecast_summary.csv:{i+2}; 16 seeds x 3 arms",fcgen)
    sources = {"table_main":"preds/*_daily.csv","table_controls":"preds/*_daily.csv","tables":"preds/*_daily.csv",
               "table_split":"preds/*_daily.csv / results_SPLIT300/*_daily.csv",
               "table_backbone":"preds/*_daily.csv / results_BB/results_BB*/daily/*.csv",
               "table_fixed":"r3_out/industry_06c_persistence.csv",
               "table_daily":"r3_out/table7_pairs.csv",
               "table_subperiod":"preds/*_daily.csv / w611/annual_returns.csv",
               "table_portfolio":"w611/robust_metrics.csv"}
    for i,r in enumerate(records("cells.csv"),2):
        t = r["table"]
        if t=="table_budget":
            continue
        loc = t+".tex:"+r["tex_line"]
        if t=="table_fixed":
            loc = "sec_appendix.tex:"+str(103+int(r["tex_line"]))
        add("stock cells",loc,r["row"]+" number "+r["number_in_row"],r["display"],sources[t],
            f"Numeric position after row identifiers. See recomputed/cells.csv:{i}")
    add("survey","table_seeds.tex:25-77","coded studies excluding this paper",25,"analysis/survey.csv:2-26",
        "Count unique cited studies and check transcription only. Literature coding is manual.")
    with (OUT/"NUMBERS.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["group","paper_location","quantity","reported","source_files","command","original_generator","derivation"])
        w.writerows(rows)
    print(len(rows),"trace rows written.")
