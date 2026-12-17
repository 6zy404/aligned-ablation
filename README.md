# Aligned Ablations for Nested Deep Networks: How Much Do Shared Initial Weights and Dropout Masks Save?

**Supplementary Material 2 · submitted to Knowledge-Based Systems** · repository: https://github.com/6zy404/aligned-ablation · archive: https://doi.org/10.5281/zenodo.25368077

Start with the saved scores. The CPU workflow checks the 16 labelled tables in the December manuscript at the level described below. It needs no GPU, internet access, model weights or benchmark downloads once NumPy and pandas are installed. It writes to `recomputed/` and leaves the supplied reference files intact.

## Quick start

Run from the directory containing this README. Use a UTF-8 terminal and Python 3.11 or 3.12. In a fresh environment install the two dependencies, or skip the first command if they are available.

```sh
python -m pip install numpy pandas
python -B -X utf8 analysis/reproduce.py
```

The replay was tested with Python 3.12.14, NumPy 2.3.5 and pandas 3.0.1. A successful run prints the checks for each stage and writes `cells.csv`, `main_holm.csv`, `c03_budget.csv`, the A1 and variance-component CSVs, five TeX tables (budget, days, ViT, learning rate and forecasting), `lr_summary.csv`, `lr_tests.csv`, `forecast_summary.csv`, `survey_counts.csv` and `NUMBERS.csv` under `recomputed/`. Repeated runs replace those outputs. The checks use numerical tolerances and the precision printed in the paper. Use the same source and reference table versions together.

## Files and scope

| Path | Contents |
|---|---|
| `preds/` | 36 daily IC and RankIC files, 18 arms in each stock universe. RIC denotes RankIC. |
| `results_SPLIT300/`, `results_BB/results_BB{300,800}/daily/` | Daily scores for 32 partial-alignment runs and 128 GRU/Transformer extensions. |
| `analysis/` | December scripts, the CPU replay, number index builder, A1 outputs in `a1_out/`, budget, variance components, survey transcription and training times. |
| `w611/`, `r3_out/` | Selected derived results for the 611-day period, pairwise tests, portfolio summaries, grouping persistence and earlier split/backbone checks. |
| `vit_cifar10/` | Training, zero-gate check, formal five-arm server results in `results/` (80 JSON files), gate transcript, analysis, CSV and TeX. |
| `lr_r16/` | Pre-specified learning-rate experiment: per-run final scores (`per_run.csv`, 480 rows), per-epoch coupling (`epochs_*.csv`), the CPU rebuild of `tab:lr` (`lr_tables.py`), the original analysis that reads raw run outputs (`r16_analyze.py`, reference only) with its printed output, the reproduction checks of each machine (`preflight/`), and the training, scheduling and environment scripts (`run_code/`). |
| `forecast_r18/` | Pre-specified forecasting experiment (ETTm1, Weather): per-run final scores with GPU and checksums (`per_run.csv`, 96 rows), the CPU rebuild of `tab:forecast` (`r18_tables.py`), the training, gate-check, scheduling and analysis code (`run_code/`), bitwise and gate-at-zero check records and tool test logs (`checks/`), and the original analysis output. The ETTm1 and Weather CSV files are not shipped; `run_code/data.py` prints and records their SHA-256 digests (ETTm1 `6ce1759b…986c9e`, Weather `34ee981d…a2ba63`). |
| `aligned_ablation_pkg/` | A small PyTorch package for the aligned construction (`build_aligned`, `PrivateDropout`, `gate_zero_check`, `paired_variance_ratio`) with tests and a CPU example; MIT licence. |
| `tables/` | Reference LaTeX fragments from the current manuscript. The persistence table was extracted from the appendix. These fragments use the manuscript's macros, citations and cross-references. |
| `protocols/` | Anonymised copies of the A1, B2, R16 (learning-rate) and R18 (forecasting) plans in Chinese, the superseded first R16 plan and the R16 and R18 deviation logs. These are local plans. No public registration or independent timestamp is asserted. |
| Root Python and shell files | MASTER, extensions, runners, diagnostics and historical analyses. `backup_server/` contains three setup/preflight scripts. |
| `NUMBERS.csv` | Current values, manuscript locations, source files, commands and calculations. Line numbers include the CSV header. Source paths are relative to this directory. |
| `DATA_SHA256.csv`, `EXCLUDED_OVER_20MB.csv` | Input checksums and a separate exclusion list. Historical digests identify files recorded in an earlier inventory. They imply no deposit or download service. |

The package omits stock-level predictions, labels, model weights, full training logs, raw benchmark data, industry history, CIFAR-10 and internal working documents. No OSF archive is required or promised. The exclusion list covers files above 20,000,000 bytes in the earlier inventory and the named data inputs. Smaller weights and prediction archives are also omitted.

## Recomputing the tables

The command in Quick start runs all rows below. Table names use LaTeX labels to avoid dependence on float numbering. Dates are restricted to 2020-07-01 through 2022-12-30 inclusive. Some input files include eight earlier look-back days. Each stock panel must have 611 common dates and seeds 0–15. The replay compares 591 numeric entries to their TeX rows, rebuilds the budget columns in the supplied layout, checks the A1, ViT, learning-rate and forecasting TeX in full after newline normalisation, compares the December CSVs and checks 25 survey rows. It does not validate every caption, statement in the text or literature judgement.

| Label | Replay step and inputs | What can be checked |
|---|---|---|
| `tab:budget` | `budget()`, daily stock panels | All eight rows, including paired SDs, Pitman–Morgan intervals, noncentral paired-t seed budgets and the budgets at the chi-square endpoints of each paired SD. SDs are printed ×1,000. The observed variance ratio and rounded power-based counts answer different questions. |
| `tab:main`, `tab:controls` | `main_pairs()`, `preds/` | Twelve contrasts per universe, six in each table. Mean, SD, correlation, positive count, paired t and exact signed-rank tests. Six adjusted probabilities are in `main_holm.csv`. |
| `tab:split` | `split()`, `preds/` and `results_SPLIT300/` | Four arms, chi-square SD intervals, variance ratios and shared seed bootstrap. Holm covers A–D only. |
| `tab:backbone` | `budget()`, baseline panels and `results_BB/` | GRU and Transformer, both universes. Re-estimates the four blocks from daily values, including Holm adjustment. |
| `tab:vit` | `december()`, `vit_cifar10/results/*.json` | Rebuilds both panels from final test counts. The saved zero-gate transcript documents a separate GPU check. |
| `tab:lr` | `learning_rate()`, `lr_r16/per_run.csv` | Recomputes $r_P$, $r_A$ with Fisher-$z$ intervals, Pitman–Morgan variance ratios and the two pre-specified Fisher-$z$ tests with Holm adjustment, plus the 619-day sensitivity analysis in `lr_tests.csv`. Per-run scores were exported from the run outputs by `lr_r16/export_per_run.py`; the weights and stock-level predictions are not shipped. |
| `tab:forecast` | `forecast()`, `forecast_r18/per_run.csv` | Recomputes the variance ratios with Pitman–Morgan intervals and Holm adjustment, $r_P$, $r_A$ and the planning projections with the functions of `run_code/analyze.py`, after checking that the three arms of each seed share one GPU and data order and that the aligned backbone starts from the baseline's. |
| `tab:days` | `december()`, daily stock panels | Re-runs A1 with 10,000 draws and 20-day blocks, including joint intervals. Also rebuilds IC, sensitivity and the post hoc variance decomposition. |
| `tab:subperiod` | `appendix()`, daily RankIC and `w611/annual_returns.csv` | Recomputes yearly differences and both paired tests. The annual returns restart every January. The 192 per-seed returns were extracted with `analysis/annual_returns.py` using the original 611-day archives. |
| `tab:spectrum`, `tab:power` | `spectrum()`, seven configurations in `preds/` | Per-model means and SDs, then median and extremes over 21 pairs and the three named CSI300 contrasts. The appendix search starts at three seeds. |
| `tab:fixed` | `appendix()`, `r3_out/industry_06c_persistence.csv` | Averages daily pair-retention shares by period, grouping, lag and universe. Computing group membership from scratch requires the market and classification inputs. |
| `tab:portfolio` | `appendix()`, `w611/robust_metrics.csv` | Averages 16 seed summaries per arm. Stock selection, turnover and return construction require stock-level inputs. Daily correlations alone cannot recover holdings. |
| `tab:daily` | `daily()`, `r3_out/table7_pairs.csv` | Recalculates rejection rates, null sizes and synchronised seed-bootstrap intervals from 3,360 saved pair tests. The optional longer route below starts with daily scores. |
| `tab:seeds` | `appendix()`, `analysis/survey.csv` | Checks citation keys, runs, spread and test fields against the hand-written table and counts run groups. Study selection and coding require reading the cited works. |

For the annual extraction, the optional syntax is `python analysis/annual_returns.py PATH_TO_611_ARCHIVES output.csv`. It reads four private `ens_compare*_preds.npz` and `ens_si*_preds.npz` files with dates and instruments. The full portfolio calculations are in `paper_robust.py`, and the grouping construction is in `r3_industry_06c.py`. These upstream workflows require additional inputs.

### Individual analyses

Run these in a **working copy**. They replace their own outputs. The original stock analysis used Python 3.11, NumPy 1.26.4, pandas 1.5.3, SciPy 1.17.1 and Matplotlib 3.11.1. Use SciPy for C03 and the optional daily tests, and Matplotlib for the A1 figure. The quick replay uses NumPy quadrature from the ViT analysis for paired t calculations and skips plotting.

```sh
python analysis/a1_decompose_paper.py
python analysis/c02_make_table_days.py analysis/a1_out/main_table.csv analysis/table_days.tex
python analysis/variance_components.py
python analysis/c03_budget_table.py
python vit_cifar10/analyze_b2.py
# Learning-rate experiment (Table tab:lr); writes to recomputed/ unless a folder is given
python lr_r16/lr_tables.py
# Forecasting experiment (Table tab:forecast)
python forecast_r18/r18_tables.py
# Tests of the aligned-construction package (needs torch and pytest)
python -m pytest -q aligned_ablation_pkg/tests
# Marginal spread of each arm and seed-bootstrap intervals for the variance ratios (Table S1; needs SciPy)
python analysis/c08_marginal_bootstrap.py
# Schematic of the random streams and the seed-count curve (needs SciPy and Matplotlib)
python analysis/c09_new_figures.py
# Checks of Proposition 2 and of the pilot step on all 16 plain-versus-aligned comparisons (fig:ratio; needs Matplotlib)
python analysis/c11_ratio_pilot.py
# Optional full daily tests and calibration, including additional Monte Carlo seeds
python r3_table7.py
```

C03 reads the MASTER daily files and `r3_out/backbone_summary.csv` for the other backbones. The quick replay independently checks all 88 budget entries from daily scores. C03 searches from two seeds for the point projections and from three for the endpoint projections. The replay uses the B2 search starting at three, which gives the same counts for these eight rows. The earlier `analysis/c01_core_recompute.py` is exploratory (4,000 draws). A1 supersedes it. The lag-20 estimate of the relative SE decrease is `1 - SE_day_inf / SE_total_now` for the aligned graph. It is below 2% in both universes at that lag. Sensitivity includes a value above 2%. For capacity branches, compare the widths of the joint intervals separately from the ratios of joint SEs.

`analysis/legacy_numbers_20261013.csv` preserves the older index for historical context. Its line numbers, status flags and references to unavailable files belong to the earlier paper. The root `repro_check.py`, `verify_all*.py`, `paper_*.py` and some training checks assume a larger research tree with internal records, weights or raw predictions. They are historical code and do not serve as the quick replay.

## Data and SHA-256

Obtain the inputs only if retraining or rebuilding upstream results. Use trusted sources for pickle-based data. Download links were not tested during packaging.

1. Follow the **opensource** data links in the [upstream MASTER README](https://github.com/SJTU-DMTai/MASTER). Place the six `csi{300,800}_dl_{train,valid,test}.pkl` files directly in `data/opensource/`.
2. For the industry history, run `python fetch_industry.py` from the root with AkShare installed. The download version was not recorded. The source can revise historical classifications, so a later `industry_raw.csv` may differ.
3. For ViT, obtain the [CIFAR-10 Python archive](https://www.cs.toronto.edu/~kriz/cifar.html). Save it as `data/cifar10/cifar-10-python.tar.gz`. The recorded digest identifies the local copy. Its identity with the server archive is unconfirmed. Extract `cifar-10-batches-py/` under `data/cifar10/` with five training batches and `test_batch`.
4. Check the relevant files against `DATA_SHA256.csv` using `python analysis/check_data.py stock` or `python analysis/check_data.py vit`. A missing or different file gives a nonzero exit code. The JSON data-choice hashes track sampling and augmentation choices, not archive bytes.

## Retraining on a CUDA GPU

Use a separate working copy for training. Keep the reference package unchanged. Commands below use Bash from the working root. Start with the code and data only, keeping saved results outside the training tree. The queues skip completed outputs. Keep `MASTER_TEST_START` unset so the training checks see the original 619 scored dates. Review worker counts for the available memory before launching parallel jobs.

### Stock experiments

The reported comparison stack used Python 3.11, PyTorch 2.9.1+cu128, CUDA 12.8, pyqlib 0.9.7 and the stock analysis versions above. Install PyTorch from the cu128 wheel index. Keep NumPy 1.26.4 and pandas 1.5.3 after installing pyqlib for compatibility with the pickles. `requirements_local.txt` is a Windows environment snapshot. Its local wheel reference has been replaced by the version pin. The older setup scripts describe specific environments and are optional.

```sh
export PYTHONUTF8=1
unset MASTER_TEST_START
mkdir -p model
python run_pool.py --universe csi300 --workers 6
python run_pool.py --universe csi800 --workers 5
python run_B.py --with-rand
python run_B800.py
python run_SI.py
for u in csi300 csi800; do
  python run_S.py "$u"
  python run_E.py "$u"
  python run_X.py "$u"
  python run_D.py "$u"
done
```

These queues cover the seven baseline configurations, graph and permutation controls, aligned models, capacity branches, industry indicator, fixed partition and demeaned inputs. The comparison protocol uses 25 epochs, learning rate 0.00001, no early stopping and seeds 0–15. The historical preflight scripts include `pre800.sh`, `preSI.sh`, `preS.sh`, `preE*.sh`, `preX.sh` and `preD.sh`. Inspect their file operations before using them in a training copy.

```sh
python run_split.py --check --workers 3 --ref .
python run_split.py --workers 8 --seeds 0-15
for u in csi300 csi800; do
  python run_backbone.py check --universe "$u"
  python run_backbone.py preflight --universe "$u"
  python run_backbone.py run --universe "$u" --workers 8
done
```

Proceed only when each check passes. Split checks use the newly trained seed-0 references. Backbone checks also use recorded metrics and may fail on another stack. Place `results_BB300/` and `results_BB800/` under `results_BB/` for analysis. Keep `results_SPLIT300/` at the root. For rescoring, copy the main queues' `model/` and `results_csi*/`, `results_B*/` (B and B800 only), `results_S*/` (S and SI only), `results_E*/`, `results_X*/` and `results_D*/` into `backup_server/`. Use an explicit tag list to avoid optional historical runs.

```sh
tags=base,base_dm,base_ffn,base_ffn_si,base_ind_si,graph_gat,graph_gat_fixed_si,graph_gat_rand1,graph_gat_rand2,graph_gat_rand,graph_gat_rand_si,graph_gat_si,gru158,gru221,lstm158,lstm221,transformer158,transformer221
python build_preds.py csi300 "$tags"
python build_preds.py csi800 "$tags"
```

Training used RTX 5090 GPUs according to the experiment records. Main weights were rescored on an RTX 5060 Ti. Across the 16 baseline MASTER runs per universe, median elapsed times per run were about 34 and 40 minutes respectively (`analysis/base_timing.csv`, CSI300 then CSI800). Jobs ran concurrently. These are per-run observations, not elapsed times for the whole sweep. The earlier guide estimates about one hour for `test_bitwise_25.py` and 40–50 seconds on CPU for `python align_minimal.py` (synthetic data). There is no verified end-to-end retraining time. Hardware changes can shift RankIC even under identical seeds. The CPU replay is tied to the published references and will flag changed results.

### CIFAR-10

Use a separate CUDA environment with NumPy and PyTorch. The formal JSONs record PyTorch 2.8.0+cu128 on an NVIDIA RTX PRO 6000 Blackwell Server Edition. Use one visible GPU. Copy the six files `b2.py`, `train.py`, `run_one.py`, `gate_test.py`, `analyze_b2.py` and `run_all.sh` to an empty directory so the 80 supplied JSONs cannot cause training to be skipped.

```sh
mkdir vit_training
cp vit_cifar10/*.py vit_cifar10/run_all.sh vit_training/
bash vit_training/run_all.sh "$PWD/data/cifar10/cifar-10-batches-py"
```

The script tests the zero gate, then runs five arms × 16 seeds × 30 epochs sequentially with one retry per failed run. Median recorded training time was about 5.3 minutes per run in the original parallel execution. Serial elapsed time can differ. To reanalyse only, use `python vit_cifar10/analyze_b2.py`.

## Licence and attribution

The contents of this package are released under the MIT licence in [LICENSE](LICENSE) (Copyright (c) 2026 Shaofei Wu and Zongyang Liu).

This work adapts [MASTER](https://github.com/SJTU-DMTai/MASTER). The upstream MIT licence and copyright notice (Copyright (c) 2025 Data Management Technology and AI) are preserved verbatim in [LICENSE-MASTER](LICENSE-MASTER) and continue to apply to the upstream material.

Third-party datasets are not included. Access to them remains subject to their respective providers' terms.
