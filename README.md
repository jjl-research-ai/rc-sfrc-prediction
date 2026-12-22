# Evaluating prediction-based knowledge transfer for shear capacity estimation in steel fiber-reinforced concrete beams without stirrups

**Manuscript workflow.** See [the study protocol](#run-the-manuscript-protocol) and [the table and figure guide](#table-and-figure-guide). The primary comparison uses **Group 1** without tensile strengths. **Group 2** adds measured or estimated splitting tensile and peak flexural strengths as a sensitivity analysis. The prediction interface and some figures default to Group 2. Select Group 1 explicitly for the primary analysis.

Train two reinforced concrete (RC) source models and use their predictions to estimate the shear response of steel fiber reinforced concrete (SFRC) beams. The default workflow needs two CSV files with measured responses. It creates the folds, selects the source models by CEI, prepares the SFRC data and saves models for local prediction. You can run it without editing Python or JSON.

[Prepare your data](data/README.md) · [Standalone RC selection](rc_training/README.md)

This repository includes source code, blank templates and synthetic examples. Experimental data, fitted models and study results are excluded. A run on your own data produces new models and estimates. The predictions are for research use and have no design resistance calibration.

## 1. Install once

Use Python 3.12. Open a terminal in the directory containing `train.py`. Create a virtual environment.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**All platforms**

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The requirements include the plotting libraries. The workflow runs on CPU. If an import reports a missing OpenMP runtime, install the OpenMP runtime for your platform before continuing.

## 2. Try the synthetic example

```bash
python train.py --demo --check
python train.py --demo --fit --out runs/demo
python predict_new.py --run runs/demo --input examples/SFRC_predict.csv --output outputs/demo.csv
python app.py --run runs/demo
```

Open the local address printed by the last command. Try a single row or load `examples/SFRC_predict.csv`. Use **Ctrl+C** in the terminal to stop the server. The example rows are invented for software testing. Keep them separate from experimental data. Each fit needs a new output folder.

## 3. Train with your data

Copy each header template to the destination below and add one row per specimen. Save the files as UTF-8 CSV. Avoid duplicate specimens within and across datasets. The same beam in both tables could leak target information into the source model.

| Start with | Save as | Minimum training columns |
| --- | --- | --- |
| [RC_template.csv](examples/RC_template.csv) | `data/RC.csv` | `b_mm,d_mm,a_over_d,fc_MPa,rho_pct,Vu_kN` |
| [SFRC_template.csv](examples/SFRC_template.csv) | `data/SFRC.csv` | RC columns plus `Vf_pct,AR` |

Use `2` for 2%. Enter shear capacity in kN. You can supply `tau_u_MPa` instead of `Vu_kN`. Include `Study_Key` to separate SFRC studies and `Record_ID` for stable specimen identifiers. See the [column definitions and checks](data/README.md) for units, sample size, missing strengths and optional columns.

```bash
python train.py --check
python train.py --fit
python app.py --run runs/my_models
```

The first command validates the inputs without fitting or writing a run. It does not verify that the XGBoost and LightGBM training runtimes are installed. Install all requirements before fitting. The second saves two RC models and 24 SFRC models in `runs/my_models`. For a new experiment, add `--out runs/experiment_02`. Existing run directories are protected. To use different filenames, pass `--rc path/to/rc.csv --sfrc path/to/sfrc.csv` to both the check and fit commands. Quote paths containing spaces.

## 4. Predict new specimens

Leave the measured responses out of prediction files. Use the example headers. The command below uses the default SFRC settings of Group 2, HTL, XGB and shear capacity. The second example uses the locked RC model for nominal shear strength.

```bash
python predict_new.py --run runs/my_models --input examples/SFRC_predict.csv --output outputs/sfrc.csv
python predict_new.py --run runs/my_models --mode source --target tau_u_MPa --input examples/RC_predict.csv --output outputs/rc.csv
```

Read `predicted` together with `output_unit`, `nonpositive_prediction` and `outside_marginal_training_range`. The range check compares individual predictors with their training limits. It cannot establish joint coverage. Choose an unused output filename to keep previous CSV exports.

| Option | Choices |
| --- | --- |
| `--target` | `Vu_kN` for shear capacity or `tau_u_MPa` for nominal shear strength |
| `--family` | XGB, RF, GBT |
| `--group` | Group1 uses geometry, material and fiber properties. Group2 adds measured or completed tensile strengths. |
| `--variant` | TO uses target inputs alone. HTL adds the response-specific RC prediction. |

HTL computes the RC value automatically. For a sensitivity check only, `--source-mode manual` requires a numeric `source_pred` in the selected response unit. The code also computes the automatic reference, so the locked RC model must be available.

The interface runs on the local machine at `http://127.0.0.1:8765` by default. Add `--port 8766` if that port is occupied or `--no-browser` to start the server without opening a tab.

## 5. Evaluate and plot

Use a separate run for evaluation. Start with two repeats to check the workflow. To avoid fitting RC again, reuse a trusted run you created in step 3.

```bash
python train.py --source-run runs/my_models --check --evaluate --repeats 2 --shares 0.6 1
python train.py --source-run runs/my_models --fit --evaluate --repeats 2 --shares 0.6 1 --out runs/pilot
python plot_target.py --results runs/pilot --out outputs/figures --learning-curves
```

For 25 matched random holdouts with the full training pool, use `--evaluate` without the pilot options. To evaluate both random and study-disjoint splits, supply study identifiers and add `--split-mode both`. The study protocol keeps every held-out study outside its training pool. The examples below use the original two input files.

```bash
python train.py --check --evaluate
python train.py --fit --evaluate --out runs/random25
python plot_target.py --results runs/random25 --out outputs/random25
```

The full grid uses 25 repeats, two split protocols and ten fractions from 10% to 100% of the training pool. It adds Extra Trees (ET) to evaluation. This amounts to 8,000 paired comparisons before aggregating across repeats and can take substantial CPU time. Check the grid before starting. Increase `--workers` only if sufficient CPU and memory are available.

```bash
python train.py --check --full-study
python train.py --fit --full-study --workers 2 --out runs/full
python plot_target.py --results runs/full --split-mode study --group Group2 --target Vu_kN --learning-curves --out outputs/study
```

ET is available for evaluation through `--with-et` or `--full-study`. The interface and plots use XGB, RF and GBT.

### Run the manuscript protocol

The preceding examples generate new RC folds. To use the study's recorded folds, place the original CSVs in `data/` under the names below. Retain the original row order, record IDs and study labels. Use the recorded RC assignments, indexed 0 through 4. These files are separate from the synthetic examples. The full grid includes both protocols at all ten training fractions. The manuscript summarizes the study-grouped validation at 100%.

```bash
python train.py --check --full-study --rc data/RC.csv --sfrc data/SFRC.csv --folds data/RC_fold_assignments.csv --seed 20261017
python train.py --fit --full-study --rc data/RC.csv --sfrc data/SFRC.csv --folds data/RC_fold_assignments.csv --seed 20261017 --out runs/manuscript
python plot_target.py --results runs/manuscript --split-mode random --group Group2 --target Vu_kN --learning-curves --split-learning-curves --out outputs/manuscript
```

Check the recorded RC validation sizes (163, 159, 160, 158, 154), the selected source families (ET for capacity and GBT for nominal shear strength) and the generated SFRC assignments against the study records. SFRC assignments are generated from the seed and the input order. The plot command uses saved results without fitting a model. For primary Group 1 plots, pass `--group Group1` and use a separate output directory.

### Interpret the plots

- `--learning-curves` follows the calculation in Fig. 7. For each training fraction, each tested beam contributes one mean prediction across its held-out appearances. R², RMSE and MAE are calculated across these beams with equal weight. The original random-split analysis covered 227 beams, each tested 2 to 14 times. The number of beams in a new run can vary. The files beginning with `Learning_specimen_averages_` include a `_data.csv` with the plotted scores, fractions and coverage. The endpoint uses the same calculation as the corresponding parity plot.
- `--split-learning-curves` draws the mean of the metrics calculated separately on each test set. Shading shows one sample SD above and below the mean where available. These plots and their `_data.csv` files start with `Learning_split_mean_SD_`. Use split-level results to assess individual fits and paired comparisons.
- Both options require at least two saved fractions. Use either option or both. A parity plot is always produced, using the largest saved training fraction unless `--availability` specifies another. The curves include all fractions. See `CAPTIONS.txt` and `figure_provenance.json` for the aggregation method and input files.

### Table and figure guide

Use the manuscript run above with the original data for study comparisons. The model-fitting procedure and split generation are unchanged. The commands below calculate diagnostics from the inputs or saved evaluation outputs. Each needs a new output directory. Keep the results private because some contain observed responses and individual predictions.

```bash
python manuscript_intervals.py --results runs/manuscript --out outputs/intervals
python manuscript_errors.py --results runs/manuscript --out outputs/errors
python manuscript_tensile.py --results runs/manuscript --out outputs/tensile
python manuscript_equations.py --sfrc data/SFRC.csv --rc data/RC.csv --out outputs/references
```

| Location | Calculation and inputs |
|---|---|
| Section 2.1 and Appendix C | Compare the recorded RC fold assignments and CEI tables with the run under `source_selection/tables/`. CEI is averaged over the five folds with equal weights. |
| Table 1, Section 2.2 and Fig. 13(b–f) | `manuscript_equations.py` scores each of the five reference equations once per beam and calculates the distances using the RC data. R8 and R20 are preliminary screens only. The ACI lower bound is a design reference. The residual-strength equation was not evaluated. |
| Appendix B and R4 | `manuscript_tensile.py` compares candidate equations on all measured values (B1 and R4a), checks the completed inputs and ranks candidates using training measurements only (R4b). Preserve measured values and leave unavailable cells blank in the raw input. Full coverage of the two protocols and ten fractions requires `--full-study`. Reranking does not refit the Group 2 shear models. Their published inputs use the fixed equations. |
| Figs. 7 and 8 | Use `--learning-curves` for Fig. 7 and the beam averages in `outputs/errors/` for Fig. 8. A beam tested several times contributes once after its predictions are averaged. |
| Tables S1–S12 and S14–S17 | `manuscript_intervals.py` writes `supplement_random_intervals.csv` from the random test metrics in `tables/metrics_by_split.csv` for XGB, RF, GBT and ET. Supplement p. S1 uses untruncated limits equal to the mean ± t(0.975,24) × sample SD × sqrt(1/25 + 68/n), with n the number used for fitting at that fraction. |
| Tables S18–S19 | Filter the split summaries and `tables/paired_HTL_minus_TO.csv` to study holdouts, full availability and XGB, RF or GBT. The corrected intervals use the mean test-to-training size ratio. |
| Tables S20–S25 | Filter the paired file to random splits, capacity and the three main algorithms. Read `delta_mean`, the paired SD, corrected limits, wins, ties and the exploratory two-sided signed-rank p-value. The additional Holm-adjusted test in the code is separate from the pointwise intervals in the supplement. |
| S13, S26–S27, Section 5.3 and R12–R13 | `manuscript_errors.py` compares the direct and converted predictions on matched test rows for S13. It uses beam averages for the Group 2 XGB error subgroups. The a/d = 2.0 exclusion in R12–R13 is applied during scoring only. |

These commands provide the underlying calculations. Exact historical scores require the original records, folds, software and split checks. The single-split SHAP plots and the reply-specific permutation experiment are outside these commands. No experimental records, private review links or fitted estimators are distributed here.

## How the models are selected

1. **RC source selection.** The same five validation folds are shared by ET, RF, XGB, GBT and LightGBM. For each response, minimize the unweighted mean of `CEI = (RMSE + MAE) / (2 × SD of observed validation responses)` with population SD. Exact ties favor higher mean R² and then alphabetical family order. Refit each winner on all RC rows and lock it. Both families may change when the data change.
2. **Transfer.** Generate one source prediction per response and SFRC specimen. Only the HTL model receives the matching prediction. SFRC responses play no part in RC model selection. The RC models stay fixed for all SFRC splits.
3. **Final SFRC models.** Tune each of three families for two input groups, two responses and two variants with five-fold cross-validation. Use study groups when supplied, otherwise shuffled specimen folds. Select the highest mean validation R², breaking exact ties by lower mean RMSE and then candidate order. Refit on all SFRC data. These models serve predictions.
4. **Independent fitting inside evaluation.** For each repeat, reserve about 30% for testing. Fractions refer to the remaining training pool. Keep the same test set across fractions and use nested training subsets. Pair TO and HTL on identical rows, folds and estimator seeds. Tune each variant within the training subset with up to three inner folds. Score only the outer test rows. Evaluation never loads the all-data SFRC models.

For paired differences, positive R² and negative RMSE or MAE favor HTL. The output includes an approximate corrected 95% interval using `SD(differences) × sqrt(1/repeats + mean(n_test/n_train))` as the standard error. The corresponding corrected resampling t test has a separate Holm adjustment within each metric across the run, with 320 contrasts per metric on the full grid. The column `delta_mean` always uses HTL minus TO. In `improvement_mean`, the error signs are reversed so positive values always favor HTL.

The two-sided Wilcoxon signed-rank test omits exact zero differences. Treat its unadjusted p-values as exploratory because repeated test sets overlap and multiple comparisons are made. Single repeats and all-tie cases have no Wilcoxon p-value. The resampling calculation assigns 1 to an all-tie contrast with multiple repeats and leaves a constant nonzero difference untested.

## Optional RC steps

```bash
python train.py --rc-only --fit --out runs/rc
python train.py --source-run runs/rc --sfrc data/SFRC.csv --fit --out runs/target
```

For previously assigned RC folds, include `--folds data/RC_fold_assignments.csv` in the initial check and fit. The file must map every `Record_ID` to one fold from 0 through 4. The automatic shuffled folds differ from the original grouped RC allocation. Retain the recorded assignments and row order to reuse it. The default seed is 20261017. The `--seed` option changes generated RC folds and SFRC randomization. The CEI script keeps its fixed RC estimator seeds.

Only load trusted model files. A reused run needs both RC pipelines and a lock in `source_selection/selection_lock.json` or `input/source_lock.json`. The code checks the declared CEI selection rule, feature order and model hashes. RC-only prediction also requires the matching `data/RC.csv`. For an external source folder, `--rc` can supply a byte-identical reference. SFRC fitting and HTL prediction can proceed without that reference.

## Where to find the files

Paths below are relative to your run directory. Keep the run private because it contains specimen measurements and models.

| Path | Contents |
| --- | --- |
| `source_selection/tables/` | RC assignments, candidate scores and winners for a new source fit |
| `models/` and `source_selection/selection_lock.json` | Two locked RC pipelines and their provenance |
| `input/frozen_model_inputs.csv` and `input/source_lock.json` | Prepared SFRC rows, RC predictions and matching source information |
| `deployment/` | SFRC snapshots, hashes, five-fold assignments and candidate selection tables |
| `run_config.json` and `complete.json` | SFRC settings and a completion marker written after all requested tasks finish |
| `tables/metrics_by_split.csv` and `tables/metrics_mean_SD.csv` | Evaluation metrics by split and summaries |
| `tables/paired_HTL_minus_TO.csv` | Paired differences, intervals and exploratory tests |
| `tables/outer_and_inner_assignments.csv.gz` and `tables/split_seed_schedule.csv` | Split membership and seeds |
| `tables/inner_validation_scores.csv` and `tables/heldout_predictions.csv.gz` | Tuning records and predictions for each test set |
| `tables/OOS_averaged_predictions_DIAGNOSTIC.csv.gz` | One mean held-out prediction per tested specimen and configuration for the parity plots and Fig. 7 learning curves |

Preserve your raw CSV files, row order, any supplied folds, package versions and settings for repeat runs. The input files, assignments and original environment are needed to compare with historical results. This distribution provides the procedure and synthetic examples.

## Software checks

```bash
python -m unittest discover -s tests -v
python train.py --demo --check --full-study
cd rc_training
python -m unittest discover -s tests -v
cd ..
```

Run `python train.py --help` for all options. The tests check behavior on synthetic inputs. Predictive accuracy for a new dataset requires its own validation.
