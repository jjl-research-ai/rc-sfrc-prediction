# RC source model selection by CEI

**Using your own CSV files?** Start in the [repository root](../README.md). Run `python train.py --rc-only --fit --out runs/rc` for RC alone or `python train.py --fit` for the two-table workflow. Both commands generate five shuffled RC folds unless you pass `--folds`. They save the reference CSV for source-only prediction.

## Using recorded RC assignments

This standalone script reconstructs the reinforced concrete (RC) pretraining procedure described in Section 2.1 and Appendices A and C. It selects a model for shear capacity (`Vu_kN`) and a separate model for nominal shear strength (`tau_u_MPa`). Selection uses RC data alone. This standalone entry point requires the specimen data and the recorded fold assignments.

## Reproduce the RC comparison from Zenodo

With the dependencies below installed, run this command from `rc_training/` using the unedited workbook and the recorded assignments in the repository’s `data/` directory.

```bash
python train_rc_cei.py --rc-xlsx ../data/RC_Shear_Database_Public_v1.1.xlsx --folds ../data/RC_fold_assignments.csv --fit --out runs/c1a
```

Use the original order of the `Data` sheet. The code derives missing RC strengths as `1000 × Vu_kN / (b_mm × d_mm)` in MPa and rounds them to **12 significant digits** before fitting and validation. Supplied strengths are preserved. Both entry points use the same calculation. See the [table comparison instructions](../README.md#reproduce-table-c1a).

A workbook export has different file bytes from the archived analysis CSV, which contained additional columns. The hash message reports file identity only. Workbook runs record the original workbook hash and save the exported reference under `data/RC.csv` in the run directory.

## Check the inputs

Use a Python 3.12 virtual environment. Run these commands from the directory containing `train_rc_cei.py`. Replace the example input paths with your own.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train_rc_cei.py --archive "recorded_inputs.zip" --check
```

The default action is `--check`. It validates the input tables, reports whether their SHA-256 hashes match the recorded inputs, and exits without fitting or scoring a model. A mismatch flags a separate run and does not block fitting.

Here `recorded_inputs.zip` stands for your own archive. Its two UTF-8 CSV files may sit at the root or inside one common top-level directory. The same files can be passed directly. A CSV export with the original v1.1 column names is also accepted.

```bash
python train_rc_cei.py --rc-csv data/RC.csv --folds source_selection/tables/RC_fold_assignments.csv --check
```

| File | Required columns |
| --- | --- |
| `data/RC.csv` | `Record_ID`, `b_mm`, `d_mm`, `a_over_d`, `fc_MPa`, `rho_pct`, `Vu_kN` (optional `tau_u_MPa`) |
| `source_selection/tables/RC_fold_assignments.csv` | `Record_ID`, `fold` (integer labels 0 through 4) |

Use percentage points for `rho_pct` (2 for 2%). Each record must occur once in each file. The script aligns rows by ID and checks `Study_Key` when present in both tables. To repeat the recorded split, retain the original fold assignments.

The grouping check in Section 2.1 matched `b_mm`, `d_mm`, `a_over_d` and `rho_pct` exactly. Only for this check, `fc_MPa` was rounded to the nearest 1 MPa, with ties rounded upward. This reproduced all 703 recorded groups for the 794 RC beams. Model fitting used the original values. Each group stayed within one fold, although different groups from the same study could appear in different folds.

## Optional independent training run

To perform cross-validation and refit the selected models, specify both `--fit` and a new output directory. Existing directories are protected.

```bash
python train_rc_cei.py --archive "recorded_inputs.zip" --fit --out runs/rc_01
```

1. Each response uses the same five validation folds for Extra Trees (ET), random forest (RF), XGBoost (XGB), histogram gradient boosting (GBT), and LightGBM (LGBM). Each pipeline learns feature medians on its training fold. The script uses the recorded estimator seeds and fixed hyperparameters.
2. Each fold has `CEI = (0.5 × RMSE + 0.5 × MAE) / SD(y_validation)`. The denominator uses the observed validation responses and divisor *n* (`ddof=0`).
3. The lowest unweighted mean CEI across the five folds wins for each response. Exact ties favor higher mean fold R², then alphabetical family order. The script ranks unrounded scores without loading prior results or saved winners. The reported between-fold standard deviations use `ddof=1`.
4. The winning pipeline for each response is refitted once on all RC records. Cross-validation scores describe model selection. Independent test performance requires a separate evaluation.

## Outputs and use with the prediction repository

The new run directory contains the two pipelines under `models/`, settings and input hashes in `source_selection/protocol_before_fit.json`, and fold metrics, rankings and selections under `source_selection/tables/`. The script writes `source_selection/selection_lock.json` last. It records the chosen families, feature order and pipeline hashes. Keep both original CSVs with your run records.

From the prediction repository root, load a trusted run with its own lock file. This example assumes the script directory is `rc_training/` and you trained there.

```python
from pathlib import Path
from rc_sfrc.prediction import source_model

run = Path("rc_training/runs/rc_01")
model, lock = source_model("Vu_kN", root=run)
```

For `predict_source` with CSV or archive inputs, also place a byte-identical copy of the input `RC.csv` at `<run>/data/RC.csv` for range checks. The full SFRC interface requires separate target models and deployment metadata. Each HTL snapshot must match its original RC model hash. Keep newly fitted files separate from existing deployments, since even the same selected family can produce different model files.
