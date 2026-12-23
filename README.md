# Evaluating prediction-based knowledge transfer for shear capacity estimation in steel fiber-reinforced concrete beams without stirrups

## Train and predict with your own beam data

Use two CSV files or supply the RC table as an Excel workbook to train reinforced concrete (RC) source models and steel fiber-reinforced concrete (SFRC) target models. The software selects the RC models by composite error index (CEI), trains the SFRC models and saves them locally for predictions. You can compare target-only learning (TO) with heterogeneous transfer learning (HTL) on matched test sets. You can also export specimen-level SHAP values and model-specific feature importance (step 6).

[Open the prediction interface (Fig. D1)](#single-beam-view-fig-d1) · [Prepare your data](data/README.md) · [Run the complete Zenodo study](#reproduce-the-zenodo-study) · [Reproduce Table C1a](#reproduce-table-c1a) · [Standalone RC selection](rc_training/README.md)

The repository includes input templates and synthetic examples. Supply your own measurements or use the Zenodo workbooks for the full study and Supplementary Tables S28–S30. The full training datasets and fitted models are excluded. Results depend on your data and are intended for research. The models have no design resistance calibration.

### Reproduce the ACI comparison (Tables S31–S32)

The [ACI comparison folder](09_ACI_Comparison/README.md) includes the inputs and held-out predictions for 24 beams from Singh and Jain. To recalculate the comparison without downloading the full datasets or fitting models, run the following command from the repository root with Python 3.9 or later.

```bash
python 09_ACI_Comparison/compare.py
```

The script regenerates `beam_results.csv` and `summary.csv` in that folder using only the Python standard library.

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

Models train on the CPU. If an import reports a missing OpenMP runtime, install the OpenMP runtime for your platform before continuing.

### Reproduce the Zenodo study

Use the original files from [Zenodo record 25509284](https://doi.org/10.5281/zenodo.25509284). Place the five files below in a local directory such as `data/zenodo`. Decompress the assignment CSV if necessary. Preserve the original workbook order, CSV bytes and filenames.

- `RC_Shear_Database_Public_v1.1.xlsx`
- `SFRC_Shear_Database_Public_v1.1.xlsx`
- `RC_fold_assignments.csv`
- `outer_and_inner_assignments.csv`
- `split_seed_schedule.csv`

Run from the repository root. The first command checks the files and schedule without fitting. The second trains from the workbooks in a new directory. The third reproduces the first random holdout's SHAP analysis.

```bash
python train.py --zenodo-dir data/zenodo --check
python train.py --zenodo-dir data/zenodo --full-study --fit --workers 4 --out runs/zenodo
python explain_shap.py --run runs/zenodo --repeat 0 --out runs/zenodo_shap
```

The `--zenodo-dir` option implies `--full-study`. It verifies the five file digests, uses the recorded RC folds, and fits both source models anew. There are 25 repeats at each of ten training fractions in random and study-grouped holdouts. Each of the 8,000 matched comparisons fits TO and HTL using six candidates and three inner validation folds. The command checks the generated assignments and seeds against the two Zenodo ledgers before running the additional XGB analyses. Use a fresh output directory for each run. The file `complete.json` appears only after all requested analyses finish.

**SFRC precision.** The code computes missing responses from the original measurements, then expresses numeric training measurements and both responses with 12 significant digits. It computes the reinforcement index, missing tensile strengths and RC predictions afterwards. It writes `input/frozen_model_inputs.csv` and reads this file with the pinned pandas default numerical parser before training, including GBT. Identifiers remain text. The parser matters because tiny differences in derived variables can change histogram splits. Training, model selection and score aggregation use full numerical precision.

**Study labels.** The SFRC workbook column `Lf_over_Df_reported` supplies `AR`. The ledger supplies `Study_Key` by `Record_ID` for all repeated evaluations. The five-fold tuning of the all-data application models in Figure D1 uses the workbook's `Reference_ID`. The code verifies that both label systems describe the same 27 studies. Shuffled grouped folds can depend on the ordering of the group names.

**Supplementary sensitivity analyses.** The command writes `sensitivity/S28.csv`, `S29.csv`, `S30_A.csv` and `S30_B.csv` alongside equation choices, inner validation scores, test predictions and fit counts. Group 2 compares fixed equations, selection on the outer training set and selection within the inner folds. Group 1 compares scoring after excluding beams at a/d = 2.0 with refitting on the restricted cohort. For these checks, all 25 full-availability random holdouts retain their original assignments. To repeat only these analyses on a completed study, choose another unused output directory.

```bash
python -m sfrc_training.sensitivity --run runs/zenodo --data data/zenodo --out runs/sensitivity_repeat
```

**Split-level scores.** Use `tables/metrics_by_split.csv` for fresh scores. For direct comparison with the original CSV export, use `tables/metrics_by_split_archival.csv`. This second file repeats the original CSV read before saving the combined metric table. Values on a rounding boundary can differ at the last displayed digit. Neither score table is an input to model fitting.

### Reproduce Table C1a

Place the original Zenodo v1.1 RC workbook and its recorded fold file in `data/`. Keep the row order in the `Data` sheet. Run this command from the repository root with a new output folder.

```bash
python train.py --rc-only --fit --rc data/RC_Shear_Database_Public_v1.1.xlsx --folds data/RC_fold_assignments.csv --out runs/c1a
```

This run uses 794 RC beams and five validation sets of 163, 159, 160, 158 and 154 beams. The `--folds` argument is essential for this comparison. Omitting it creates a new shuffled partition. No SFRC file is needed.

For each missing RC nominal shear strength, the code computes `1000 × Vu_kN / (b_mm × d_mm)` in MPa and rounds it to **12 significant digits** before cross-validation and final fitting. This reproduces the precision of the stored RC responses. The code retains supplied strengths and uses unrounded scores for selection.

Open `runs/c1a/source_selection/tables/RC_candidate_CV_mean_SD.csv`. For each target and family, compare the five-fold mean and sample SD of R², RMSE, MAE and CEI with Table C1a. Use two decimals for RMSE and MAE in kN and three for the remaining cells. The two CEI columns give the mean and sample SD for Table R11a. The software calls LightGBM `LGBM`.

## 2. Try the synthetic example

```bash
python train.py --demo --check
python train.py --demo --fit --out runs/demo
python predict_new.py --run runs/demo --input examples/SFRC_predict.csv --output outputs/demo.csv
python explain_shap.py --run runs/demo --repeat 0 --out outputs/demo_shap
python app.py --run runs/demo
```

Open the local address printed by the last command. Try a single beam or choose **Run** and then **Batch CSV** to load `examples/SFRC_predict.csv`. Use **Ctrl+C** in the terminal to stop the server. The example rows are invented for software testing. Keep them separate from experimental data. Each fit needs a new output folder.

### Single-beam view (Fig. D1)

After installation, run `python app.py` to open Fig. D1. Without a model folder, the form shows [one precomputed example](examples/D1_example.json) for an illustrative beam. The RC source model (ET) predicted **111.27 kN**. The Group 2 SFRC model (HTL-XGB) used that estimate as an additional input and predicted **232.69 kN**. These values illustrate model use and do not measure test performance.

Changing any input or model setting clears both example outputs. **Restore example** resets the form. The reinforcing index updates as you type. The example does not enable prediction or CSV export. Opening a trained run hides the example outputs. Select **Predict** to calculate results with that run.

```bash
python app.py --run runs/demo
```

Use this command after fitting the synthetic example in step 2, or replace `runs/demo` with the path to your trained models. The starting configuration is Group 2, HTL-XGB, shear capacity. The example fiber volume fraction of 1.0% and aspect ratio of 65.0 give a reinforcing index of 0.65. The fields are editable. The source family shown before loading models describes the study configuration. The loaded run determines the actual source for each response and can select a different algorithm.

**Reproducing the displayed capacities.** Complete the [Zenodo study](#reproduce-the-zenodo-study) above and start the application with its trained models.

```bash
python app.py --run runs/zenodo
```

Select **Predict** with the starting values unchanged. The application uses all 794 RC and 227 SFRC records. The shear capacity source is ET. The Group 2 HTL-XGB model uses a five-fold study-based selection and a final fit on all SFRC rows. This demonstration is separate from the 25 held-out evaluations. The synthetic demo uses different data.

**Browse** lists available model configurations in the active run. **Load Models** refreshes that list. To use a different trusted folder, restart with `--run`. Predictions require a compatible model bundle. Select either shear capacity (kN) or nominal shear strength (MPa). Displayed outputs use two and three decimal places, respectively. Downloaded predictions retain the server precision. **Run** opens the full workspace for batch input and RC-only predictions. Select **Study view · Fig. D1** to return to the single-beam form.

The local server also accepts `--study` to open the single-beam form explicitly or `--workspace` to open the full workspace directly. The two forms use the same prediction routine. To compare their results, enter the same inputs, including the tensile strengths, and select the same model.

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

Use the headers in [SFRC_predict.csv](examples/SFRC_predict.csv) or [RC_predict.csv](examples/RC_predict.csv). Replace the example rows with new specimens. Omit measured responses. In the local app, choose **Run** and then **Batch CSV** to compare predicted values in the batch preview and download all predictions.

The first command selects **Group 1** (the primary input set) for SFRC shear capacity with HTL and XGB. It needs no tensile strengths. The CLI and local app default to **Group 2**, which uses measured or estimated splitting tensile and peak flexural strengths. The second command uses the RC model alone to estimate nominal shear strength.

```bash
python predict_new.py --run runs/my_models --group Group1 --input examples/SFRC_predict.csv --output outputs/sfrc.csv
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

## 5. Compare models on held-out data

Use a separate run for evaluation. Start with two repeats to check the workflow. To avoid fitting RC again, reuse a trusted run you created in step 3.

```bash
python train.py --source-run runs/my_models --check --evaluate --repeats 2 --shares 0.6 1
python train.py --source-run runs/my_models --fit --evaluate --repeats 2 --shares 0.6 1 --out runs/pilot
```

For 25 matched random holdouts with the full training pool, use `--evaluate` without the pilot options. To evaluate both random and study-disjoint splits, supply study identifiers and add `--split-mode both`. The study protocol keeps every held-out study outside its training pool. The examples below use the original two input files.

```bash
python train.py --check --evaluate
python train.py --fit --evaluate --out runs/random25
```

The full grid uses 25 repeats, two split protocols and ten fractions from 10% to 100% of the training pool. It adds Extra Trees (ET) to evaluation. This amounts to 8,000 paired comparisons before aggregating across repeats and can take substantial CPU time. Check the grid before starting. Increase `--workers` only if sufficient CPU and memory are available.

```bash
python train.py --check --full-study
python train.py --fit --full-study --workers 2 --out runs/full
```

ET is available for evaluation through `--with-et` or `--full-study`. The prediction interface offers XGB, RF and GBT. For study holdouts supply complete `Study_Key` values and enough independent studies for the inner folds. Use `--check` to validate the split schedule before fitting.

To reuse a recorded RC partition, keep the original row order and give both commands the same fold file. The example assumes a dataset suitable for both random and study holdouts.

```bash
python train.py --check --full-study --folds data/RC_fold_assignments.csv --seed 20261017
python train.py --fit --full-study --folds data/RC_fold_assignments.csv --seed 20261017 --out runs/recorded
```

The SFRC split schedule is generated from the data, input order, study labels and seed. Use the saved assignments and seed schedule to check repeat runs. For new data without predefined RC folds, omit `--folds`.

## 6. Export SHAP values and feature importance

Start with a completed SFRC run you trust. The command works with either the standard fit in step 3 or a run that also includes evaluation. If you have an earlier installation, first rerun `python -m pip install -r requirements.txt`.

```bash
python explain_shap.py --run runs/my_models --repeat 0 --out outputs/shap_r0
```

For the example in step 2, replace `runs/my_models` with `runs/demo`. Choose a new output directory for every export. These files contain specimen information. Keep them private.

| File | Contents |
| --- | --- |
| `shap_values.csv` | One row per specimen, model and predictor. Includes `Record_ID`, the input value, signed SHAP value, base value and prediction. |
| `feature_importance.csv` | One row per predictor and model. Includes `mean_abs_shap`, `normalized_importance`, descending `rank` and the number of specimens explained. |
| `metadata.json` | Selected repeat, seed, training and test counts, tuning choices, source sample, SHAP settings and whether the predictions were checked against a saved evaluation. |

**SFRC models (Sections 4.3–4.4).** The command uses one random holdout and the entire training pool for that split. With 227 rows, this gives 159 training and 68 test specimens. It tunes and refits four HTL-XGB models inside the training pool, then explains the same test rows for both groups and both responses. Each model uses its response-specific RC prediction as one input. Group 2 also includes the two measured or completed tensile properties. No all-data SFRC model is used. If the run includes the corresponding full-pool random evaluation, the export checks IDs and predictions against it.

**RC model.** The fifth explanation uses the locked RC nominal-strength model with its five original predictors. The default sample is its own fitting data (`RC_fit`), so these are in-sample explanations. To explain that fixed model on the same held-out SFRC specimens, add `--source-sample sfrc-test`. Use this option if a reused source run lacks the matching RC reference CSV. The Group 2 nominal-strength rows serve both comparisons in Section 4.4.

**Reading the results.** Filter by `model`, `group` and `target`. Within each specimen, add the base value once to the sum of signed contributions to recover the prediction in kN or MPa. The exporter checks this identity within numerical tolerance. For each predictor, average the absolute SHAP values over the explained rows and divide by the largest such mean in the same model. The largest score is 1. If all contributions are zero, all scores are 0. Ties share the best tied rank. Correlated predictors can share information, so these scores describe the fitted model and do not establish physical causes.

**Reproducibility.** Use a zero-based `--repeat` within the run's repeat count (normally 0–24). The default, `--repeat 0`, selects the first random split as described in Section 4.3. Reproducing the original test specimens requires the same row order and archived partitions. The RC fitting sample and tree-path-dependent Tree SHAP on raw regression outputs are defaults for new analyses. Exact reproduction also depends on the RC sample and explainer settings. This command writes numerical results only.

## How the models are selected

1. **RC source selection.** The same five validation folds are shared by ET, RF, XGB, GBT and LightGBM. For each response, minimize the unweighted mean of `CEI = (RMSE + MAE) / (2 × SD of observed validation responses)` with population SD. Exact ties favor higher mean R² and then alphabetical family order. Refit each winner on all RC rows and lock it. Both families may change when the data change.
2. **Transfer.** Generate one source prediction per response and SFRC specimen. Only the HTL model receives the matching prediction. SFRC responses play no part in RC model selection. The RC models stay fixed for all SFRC splits.
3. **Final SFRC models.** Tune each of three families for two input groups, two responses and two variants with five-fold cross-validation. Use study groups when supplied, otherwise shuffled specimen folds. Select the highest mean validation R², breaking exact ties by lower mean RMSE and then candidate order. Refit on all SFRC data. These models serve predictions.
4. **Independent fitting inside evaluation.** For each repeat, reserve about 30% for testing. Fractions refer to the remaining training pool. Keep the same test set across fractions and use nested training subsets. Pair TO and HTL on identical rows, folds and estimator seeds. Tune each variant within the training subset with up to three inner folds. Score only the outer test rows. Evaluation never loads the all-data SFRC models.

For paired differences (HTL minus TO), a positive change in R² or a negative change in RMSE or MAE favors HTL. The output includes an approximate corrected 95% interval using `SD(differences) × sqrt(1/repeats + mean(n_test/n_train))` as the standard error. The corresponding corrected resampling t test has a separate Holm adjustment within each metric across the run, with 320 contrasts per metric on the full grid. The column `delta_mean` always uses HTL minus TO. In `improvement_mean`, the error signs are reversed so positive values always favor HTL.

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
| `tables/metrics_by_split_archival.csv` | Zenodo mode only. Split metrics after the original CSV read step |
| `sensitivity/` | Zenodo mode only. Additional refits and results for S28–S30 |
| `tables/paired_HTL_minus_TO.csv` | Paired differences, intervals and exploratory tests |
| `tables/outer_and_inner_assignments.csv.gz` and `tables/split_seed_schedule.csv` | Split membership and seeds |
| `tables/inner_validation_scores.csv` and `tables/heldout_predictions.csv.gz` | Tuning records and predictions for each test set |
| `tables/OOS_averaged_predictions_DIAGNOSTIC.csv.gz` | One mean held-out prediction for each tested specimen and configuration |

Use the per-split scores for comparisons of single fits. For a specimen that appears in several test sets, the diagnostic file averages its held-out predictions. Scoring those averages gives a different result from averaging the test-set scores. Preserve the input files, row order, assigned folds, package versions and settings for repeat runs.

## Software checks

```bash
python -m unittest discover -s tests -v
python train.py --demo --check --full-study
cd rc_training
python -m unittest discover -s tests -v
cd ..
```

Run `python train.py --help` for all options. The tests check behavior on synthetic inputs. Predictive accuracy for a new dataset requires its own validation.
