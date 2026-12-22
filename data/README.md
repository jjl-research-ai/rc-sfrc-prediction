# Prepare your beam data

Copy [RC_template.csv](../examples/RC_template.csv) and [SFRC_template.csv](../examples/SFRC_template.csv) here as `RC.csv` and `SFRC.csv`. Use one row per specimen, comma separators, UTF-8, decimal points and the exact column names below. Put only numbers in measurement cells. Keep missing optional measurements blank. The sample rows in [RC_example.csv](../examples/RC_example.csv) and [SFRC_example.csv](../examples/SFRC_example.csv) are synthetic.

From the repository root, validate your files without fitting models.

```bash
python train.py --check
```

## Complete study from Zenodo

The [study command](../README.md#reproduce-the-zenodo-study) accepts a directory with both original workbooks, the RC folds, the assignment ledger and the seed schedule. Run `python train.py --zenodo-dir data/zenodo --check` to verify the files. Add `--fit` in place of `--check` to train and generate all holdouts and S28–S30. Keep the original XLSX sheets and ledger keys. For another dataset, use the CSV workflow below.

## RC workbook from Zenodo

Use `--rc data/RC_Shear_Database_Public_v1.1.xlsx` for the original workbook or pass a UTF-8 CSV export of its `Data` sheet. The RC reader recognizes `fc_prime_MPa` as `fc_MPa` and, in that layout, uses `Reference_ID` as `Study_Key` when the latter is absent. Retain all original measurements and IDs. For Table C1a, include `--folds data/RC_fold_assignments.csv` as shown in the [reproduction command](../README.md#reproduce-table-c1a).

## Input columns

| Column | Applies to | Meaning and units |
| --- | --- | --- |
| `b_mm` | Both | Beam width in mm, positive |
| `d_mm` | Both | Effective depth to the tensile steel in mm, positive |
| `a_over_d` | Both | Shear span divided by effective depth, positive for RC and at least 2 for SFRC |
| `fc_MPa` | Both | Cylinder compressive strength in MPa, positive |
| `rho_pct` | Both | Longitudinal reinforcement as a percentage, e.g. 2 for 2% |
| `Vf_pct` | SFRC | Steel fiber volume as a percentage, e.g. 0.75 for 0.75% |
| `AR` | SFRC | Positive fiber aspect ratio. Training can derive a blank value from positive `Lf_mm` and `Df_mm` (fiber length and diameter in mm). |
| `fsp_MPa`, `fr_MPa` | SFRC, optional | Measured splitting tensile strength and peak flexural strength, respectively, in MPa. Supply positive values only. |
| `Vu_kN`, `tau_u_MPa` | Training only | Shear capacity in kN and nominal shear strength in MPa. Supply at least one positive response per row. |
| `Record_ID` | Optional | Unique specimen ID within each file. Omission generates row-based IDs such as `RC-0001`. Keep row order fixed when repeating a run. |
| `Study_Key` | Optional for random splits | Give every specimen from the same study the same text label. Complete all rows or omit the column. |

The code calculates `RI = Vf_pct × AR / 100`. Group 1 uses the shared and fiber inputs. Group 2 also uses the tensile strengths and fills missing values with the fixed equations in [preprocessing.py](../rc_sfrc/preprocessing.py). Use raw measurements so the observation flags remain accurate. The training script generates RC predictions automatically. Leave `Vf_pct` blank or set it to zero if the column appears in the RC file.

When reusing a prepared SFRC table, `fsp_observed` and `fr_observed` can identify measured values. The aliases `fsp_MPa_observed` and `fr_MPa_observed` are also accepted. Supply true or false, or 1 or 0, for every row if a flag is present. The script recomputes values marked false. Omit these columns in raw data and leave missing measurements blank.

The script derives missing responses using `tau_u_MPa = 1000 × Vu_kN / (b_mm × d_mm)` or its inverse. Derived RC strengths in MPa are rounded to 12 significant digits before training and scoring. Supplied RC responses keep their original precision. SFRC uses the original measurements to derive missing responses before converting the measured numeric inputs and both targets to 12 significant digits. The training command reads the completed features back from CSV with the default pandas numerical parser before fitting. If supplied responses disagree by more than 1% of the calculated stress plus 0.01 MPa, it warns and keeps both. Check the units before fitting.

## Fold and study checks

- Each training table needs at least 10 rows. Every validation fold must contain at least two distinct values for each response. Small or uneven studies can require more rows.
- RC selection uses five shuffled specimen folds by default, even with study labels. To reuse assignments, pass `--folds data/RC_fold_assignments.csv` with one `Record_ID` per RC row and all five `fold` labels from 0 to 4. If both tables include `Study_Key`, the labels must agree.
- Final SFRC tuning uses five folds. With `Study_Key`, it groups by study and needs at least five studies. Without labels it splits specimens randomly. To explicitly use specimen-level tuning, pass `--deployment-cv random`.
- Optional repeated evaluation uses separate holdouts and three inner folds. Study holdouts require study labels, at least three studies overall and at least two studies in each training subset. A two-study subset uses two inner folds. Check the actual plan with `python train.py --check --evaluate` or `python train.py --check --full-study`. Larger training shares can help if a validation fold is too small.

## Predict new specimens

Use [RC_predict.csv](../examples/RC_predict.csv) or [SFRC_predict.csv](../examples/SFRC_predict.csv) as a guide. Omit the response columns. Supply `AR` directly for SFRC prediction. The five shared inputs suffice for RC prediction. The local interface and CSV prediction command accept up to 5,000 rows and 2 MiB per CSV.
