# Reproducing the matched Group 2 XGB comparison

This script reconstructs the held-out shear-capacity predictions for the 24 Singh and Jain beams, using the full training pool in each of 25 random splits. The same specimens and test responses can then be used for the two ACI calculations. The script covers the machine-learning part of the comparison.

## Inputs and execution

The script looks for the training code in the repository root. For a separate checkout, pass its path with `--model-code`. Use the two original v1.1 workbooks. The script checks their file digests against the values in `sfrc_training/zenodo.py`. Select a new output directory for each run.

Run from this folder on Linux with Python 3.12, NumPy 2.3.5, pandas 2.2.3, openpyxl 3.1.5, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3 and threadpoolctl 3.6.0. The independent engine requires a C++17 compiler. It compiles `dense_boost.cpp` in a temporary directory with `g++ -std=c++17 -O3 -shared -fPIC -ffp-contract=off`. Set the environment variable `CXX` to use another compatible compiler.

```bash
python reproduce_subset.py \
  --rc /path/to/RC_Shear_Database_Public_v1.1.xlsx \
  --sfrc /path/to/SFRC_Shear_Database_Public_v1.1.xlsx \
  --engine independent --out run_independent
```

For a separate check with the original estimator, install the packages in [requirements.txt](../requirements.txt) including XGBoost 3.4.1 and run the command again with `--engine native --out run_native`. This option uses the study's XGBRegressor constructor and does not require a C++ compiler. The native option was not used to generate the reconstructed subset results.

## Calculation

1. Refit the Extra Trees source model selected in Table C1a on all 794 RC records using the study's fixed refit seed. The original model selection is not rerun.
2. Apply the study's fixed tensile-strength completion equations to Group 2. Regenerate the 25 random partitions from the workbook row order and the seed in `fixed_test_25.json`. Each split has 159 training and 68 test specimens. The archived fold ledgers are not needed for this specific random-split calculation.
3. Use the supplied training code for paired TO and HTL evaluation. Select among the six candidates separately for each model by three-fold cross-validation in each training set. The independent engine replaces only the XGB estimator. It implements squared-error gradient boosting on complete numeric data, with all rows and features available for each tree. The training sample contains fewer than 256 rows, so each distinct observed value fits in a separate bin.
4. Average the held-out capacity estimates for each beam. Each of the 24 beams appears in 4 to 11 test sets. Evaluate the two models on these beam averages, with equal weight for each beam. For the measured-to-predicted ratio, the COV uses the sample standard deviation.

## Checks and outputs

Before saving results, `check_tables.py` compares the computed statistics with the published values to two decimal places. The checks cover 25 pairs of fixed-equation RMSEs and their differences in Table S29, all 14 rows of Table S26 and all four rows of Table S27. A failed check raises an error. Agreement with these rounded summaries supports the reconstruction but cannot establish bitwise identity with the original per-beam predictions.

- `singh_jain_predictions.csv` gives specimen IDs, measured capacities, test counts and mean held-out TO and HTL capacities.
- `singh_jain_metrics.csv` summarizes errors, bias and dispersion for the 24 beams.
- `random_split_metrics.csv` records split-level scores and candidate indices for both models across the full dataset.

The independent run passed all three tables. The subset RMSE and MAE were 18.09 and 14.98 kN for TO and 18.51 and 15.97 kN for HTL. The subset covers a single experimental study. The random splits allow other beams from that study to enter training.
