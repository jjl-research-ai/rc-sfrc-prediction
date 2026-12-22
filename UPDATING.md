# Update the RC/SFRC repository

This guide covers [jjl-research-ai/rc-sfrc-prediction](https://github.com/jjl-research-ai/rc-sfrc-prediction) at commit `cc299949eeca0c796defbe2a1a6fd1bad644ae74`. There are **12 replacements, 22 additions and no required deletions**. If your checkout has changed, compare its files before replacing them.

## Apply the update once

**Using GitHub in a browser.** Extract `RC_SFRC_GitHub.zip` outside your current checkout. Open the inner `rc-sfrc-prediction` folder. At the root of your GitHub repository, choose **Add file → Upload files**. Upload the contents of that folder, keeping subdirectories intact. The top level should show `train.py` beside `app.py`. Avoid creating a nested repository folder. Include the hidden `.gitignore` file. If the upload skips it, create it at the root using the supplied contents. Review the changed paths on a new branch before merging. The ZIP itself stays off GitHub.

**Using a local Git checkout.** Save your current changes, create a branch and use either the extracted files or the optional patch. For the patch method, place `RC_SFRC_changes.patch` in the parent directory of your checkout. From the repository root, run the following commands. Stop if the check fails and compare the affected files before continuing.

```bash
git switch -c rc-sfrc-training
git apply --check ../RC_SFRC_changes.patch
git apply --index ../RC_SFRC_changes.patch
git diff --cached --stat
git diff --cached
```

The patch stores the three translated interface files as complete Git binary changes. Git reconstructs ordinary UTF-8 text files. Review them with the final command above before committing.

If you prefer copying files, merge the extracted contents into the root and review the paths below. Keep any local ignore rules. Apply only one method. Preserve your private measurements, models, runs and local changes.

## Replace these 12 files

| Existing path | What changes |
| --- | --- |
| `README.md` | Installation, two-CSV training, model selection, prediction, evaluation and plotting |
| `requirements.txt` | Shared Python 3.12 environment for training, prediction and figures |
| `requirements-plots.txt` | Keeps the previous plotting install command working |
| `app.py` | Opens a selected run with `--run` and reports available models to the interface |
| `predict_new.py` | Reads a selected run for RC or SFRC batch prediction |
| `plot_target.py` | Uses the selected run, actual specimen counts and available training fractions |
| `rc_sfrc/assets.py` | Discovers available models and reads response-specific source families |
| `rc_training/train_rc_cei.py` | Saves the fold assignment rule used by the calling workflow in the source lock |
| `rc_training/README.md` | Separates automatic RC folds from standalone use with recorded assignments |
| `web/index.html` | English input labels, units, instructions and availability information |
| `web/app.js` | Updates model choices, source labels, examples and validation messages |
| `web/style.css` | Adjusts spacing and layout for the English interface |

## Add these 22 files

| Directory | New files | Purpose |
| --- | --- | --- |
| Repository root | `.gitignore`, `train.py`, `UPDATING.md` | Local file exclusions, training command and this guide |
| `data/` | `README.md` | Column names, units, missing values and fold requirements |
| `examples/` | `RC_template.csv`, `SFRC_template.csv` | Empty headers to copy into your local data directory |
| `examples/` | `RC_example.csv`, `SFRC_example.csv` | Synthetic training examples |
| `examples/` | `RC_predict.csv`, `SFRC_predict.csv` | Synthetic prediction examples without responses |
| `rc_training/` | `__init__.py` | Allows the central command to import CEI selection |
| `sfrc_training/` | `__init__.py`, `inputs.py`, `modeling.py` | Data preparation, fold generation and final model fitting |
| `sfrc_training/` | `fixed_test_25.json`, `evaluation.py`, `paired.py` | Candidate grids, matched holdouts and paired statistics |
| `tests/` | `test_training_inputs.py`, `test_workflow.py`, `test_holdouts.py`, `test_paired.py`, `test_plot_tables.py` | Synthetic input, workflow, partition, comparison and figure checks |

All other existing files can remain unchanged. Keep the existing `rc_training/` folder and its tests. The new root command imports the CEI selector. The optional `--folds` argument lets you reuse recorded assignments.

## Verify the installation

In an active Python 3.12 virtual environment, run the checks below from the root. They use synthetic inputs and require no study data.

```bash
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests -v
cd rc_training
python -m unittest discover -s tests -v
cd ..
python train.py --demo --check --full-study
```

For a working prediction example, fit the synthetic data in a fresh output directory and open the local interface.

```bash
python train.py --demo --fit --out runs/demo
python app.py --run runs/demo
```

The full example should show 24 SFRC models and two RC responses. Stop the server with **Ctrl+C**. The two RC family names depend on the CEI results.

## What a new user edits

Only the local input files need to change. Copy the two header templates to `data/RC.csv` and `data/SFRC.csv` and add measured rows. Refer to `data/README.md` for the exact fields. Then run the commands below.

```bash
python train.py --check
python train.py --fit
python app.py --run runs/my_models
```

The fit creates `runs/my_models/input/frozen_model_inputs.csv` and `runs/my_models/input/source_lock.json`. Users do not have to create either one by hand. See `README.md` for the optional 25-repeat study, RC model reuse and figures.

## Public repository boundary

Upload only the code, English documentation, synthetic examples and blank templates. Keep private packages, experimental CSV files, recorded folds, fitted models and output folders outside the public repository. Git ignore rules apply to untracked files in a local checkout. A browser upload requires you to check the selected files directly.
