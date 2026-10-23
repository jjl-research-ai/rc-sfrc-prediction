# RC/SFRC Prediction

Python source code for a local graphical interface, CSV prediction, and target-model plots for reinforced concrete (RC) and steel-fiber-reinforced concrete (SFRC).

**This is a code-only release. Datasets, trained models, and evaluation results are currently unavailable.** The GUI opens for input and interface inspection, but prediction is disabled without the required model files. Training scripts are not included; this repository cannot reproduce the study results on its own.

## Run the GUI

Use Python **3.12**. Install the dependencies in a virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:8765` if the browser does not open automatically. Stop with `Ctrl+C`. Use `python app.py --port 8766` to change the port. Node.js and Tkinter are not required.

Single-row input, CSV input, and synthetic input examples are available. Example values illustrate the input format; they are not experimental records or prediction results.

## Prediction code

- SFRC target learners: **XGB → RF → GBT**, with XGB selected by default.
- TO (target only) and HTL (transfer learning); Group 1 and Group 2 inputs.
- Responses: `Vu_kN` (kN) and `tau_u_MPa` (MPa).
- RC source models: ET for `Vu_kN`, GBT for `tau_u_MPa`.
- HTL supports automatic source predictions or manual `source_pred` input. Manual mode still requires compatible target and source models to calculate the automatic reference value.
- Missing Group 2 tensile strengths are completed using fixed equations; supplied measurements are preserved.

Required SFRC inputs are `b_mm`, `d_mm`, `a_over_d`, `fc_MPa`, `rho_pct`, `Vf_pct`, and `AR`. Enter percentages as percent values: `2` means 2%. `RI` is calculated as `Vf_pct / 100 × AR`. Group 2 optionally accepts `fsp_MPa` and `fr_MPa`. RC source prediction uses the first five shared inputs.

## External files required for prediction

| Location | Purpose |
| --- | --- |
| `deployment/models/` | SFRC model snapshots |
| `deployment/model_hashes.json` | SHA-256 hashes of SFRC snapshots |
| `models/RC_locked_<target>.joblib` | Two RC source pipelines |
| `source_selection/selection_lock.json` | Source configuration and hashes |
| `data/RC.csv` | RC reference data for source-only range checks |

These files are **not supplied**. Snapshots must match the feature order and metadata checked in `rc_sfrc/prediction.py`; arbitrary model files are not interchangeable. Only load trusted model files. The GUI enables prediction when all expected files are present; individual files are checked when used.

With compatible files installed, use:

```bash
python predict_new.py --input input.csv --output outputs/predictions.csv --family XGB
```

## Plotting code

`plot_target.py` plots XGB, RF, and GBT in that order using teal, blue-gray, and gray-brown, with bold axes and labels. The default parity context is random split, Group 2, `Vu_kN`, and 100% training-pool availability. Plot generation requires an external `tables/OOS_averaged_predictions_DIAGNOSTIC.csv.gz`; learning curves additionally require `tables/metrics_mean_SD.csv`.

```bash
python -m pip install -r requirements-plots.txt
python plot_target.py --results /path/to/results --availability 1.0
```

Add `--learning-curves` for learning curves. No figures or evaluation tables are included.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover input handling and API behavior without data or models. They do not measure predictive accuracy. Research predictions are not calibrated design resistances.
