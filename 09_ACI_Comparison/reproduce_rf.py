"""Reproduce the Group 1 TO-RF and HTL-RF columns for Singh and Jain [9].

Use requirements.txt in the repository root and the
original v1.1 workbooks. Example from this folder (paths may be absolute):

python reproduce_rf.py --rc RC_Shear_Database_Public_v1.1.xlsx --sfrc SFRC_Shear_Database_Public_v1.1.xlsx --out rf.csv

Only IDs and mean held-out predictions for [9] are exported. These are
specimen-level random splits. Other beams from [9] can occur in training.
The published aggregate checks below are used only after fitting.
"""
import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
# Also support the original two-folder distribution.
CODE = ROOT if (ROOT / "sfrc_training/fixed_test_25.json").is_file() else ROOT / "08_Model_Code"
sys.path.insert(0, str(CODE))
from rc_sfrc.preprocessing import BASE, sha
from rc_training.train_rc_cei import REFIT_SEEDS
from sfrc_training.evaluation import _fit_pair, evaluation_seed, partition
from sfrc_training.inputs import read_beams, read_frozen
from sfrc_training.paired import _statistics
from sfrc_training.zenodo import DIGESTS, RC_FILE, SFRC_FILE

TARGET = "Vu_kN"


def prepare(rc_path, sfrc_path):
    # Workbook order matters for the specimen-level permutation.
    for path, name in [(rc_path, RC_FILE), (sfrc_path, SFRC_FILE)]:
        if sha(path) != DIGESTS[name]:
            raise ValueError(f"Expected the unmodified v1.1 workbook {name}.")
    rc = read_beams(rc_path, "RC")
    raw = pd.read_excel(sfrc_path, sheet_name="Data", engine="openpyxl")
    inputs = raw.rename(columns={"Lf_over_Df_reported": "AR"})
    inputs = inputs.map(lambda x: "" if pd.isna(x) else str(x).strip())
    data = read_beams(sfrc_path, "SFRC", measurements=inputs)
    # Refit the previously selected RC source on all 794 beams. The ET
    # constructor and seed follow rc_training/train_rc_cei.py.
    model = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(
        n_estimators=100, max_features=1.0, n_jobs=1, random_state=REFIT_SEEDS[TARGET]))
    model.fit(rc[BASE], rc[TARGET])
    data["__source_" + TARGET] = model.predict(data[BASE])
    # Preserve the package's CSV round trip before selecting RF settings.
    return raw, read_frozen(io.StringIO(data.to_csv(index=False)))


def self_test(scores):
    """Check full-availability means and sample SDs (S1), plus paired results (S21)."""
    for variant, expected in {
        "TO": (0.883, 0.037, 54.64, 16.13, 34.05, 6.18),
        "HTL": (0.903, 0.038, 48.36, 12.35, 31.34, 5.20)
    }.items():
        actual = []
        for name, digits in [("R2", 3), ("RMSE", 2), ("MAE", 2)]:
            col = scores[variant][name]
            actual.extend([round(col.mean(), digits), round(col.std(ddof=1), digits)])
        if tuple(actual) != expected:
            raise ValueError(f"Table S1 mismatch for {variant}. Check package versions.")
    for name, digits, expected in [
        ("R2", 3, (0.021, 0.035, -0.029, 0.070, 17, 0, 0.008)),
        ("RMSE", 2, (-6.28, 8.62, -18.45, 5.88, 17, 0, 0.003))
    ]:
        delta = (scores["HTL"][name] - scores["TO"][name]).to_numpy()
        stats = _statistics(delta, name, 68 / 159)
        values = [round(stats[k], digits) for k in
                  ("delta_mean", "delta_sd", "corrected_ci_low", "corrected_ci_high")]
        values.extend([stats["htl_wins"], stats["ties"], round(stats["wilcoxon_p_unadjusted"], 3)])
        if tuple(values) != expected:
            raise ValueError(f"Table S21 mismatch for {name}. Check package versions.")


def reproduce(rc_path, sfrc_path):
    raw, data = prepare(rc_path, sfrc_path)
    cfg = json.loads((CODE / "sfrc_training/fixed_test_25.json").read_text(encoding="utf-8"))
    held = {v: np.full((len(data), 25), np.nan) for v in ("TO", "HTL")}
    scores = {"HTL": [], "TO": []}
    for rep in range(25):
        scope = ("random", rep, 1.0)
        _, train, test, folds, _ = partition(data, *scope, cfg)
        if len(train) != 159 or len(test) != 68 or np.intersect1d(train, test).size:
            raise ValueError("Invalid training/test split.")
        # Same split and estimator seed for both models. Each is tuned
        # separately using only the training beams in the three inner folds.
        seed = evaluation_seed(cfg, *scope, TARGET)
        fits = _fit_pair(data, TARGET, "Group1", "RF", train, test, folds,
                         seed, cfg["candidates"]["RF"])[-1]
        for variant, pred, _, metrics in fits:
            scores[variant].append(metrics)
            held[variant][test, rep] = pred
    self_test({key: pd.DataFrame(vals) for key, vals in scores.items()})
    mask = raw.Reference_ID.eq("SFRC-R012")
    out = raw.loc[mask, ["Record_ID", "Specimen_ID"]].copy()
    if not np.array_equal(np.isfinite(held["TO"]), np.isfinite(held["HTL"])):
        raise ValueError("Mismatched holdouts between TO and HTL.")
    counts = np.isfinite(held["HTL"][mask]).sum(axis=1)
    if (len(out), counts.min(), counts.max(), counts.sum()) != (24, 4, 11, 166):
        raise ValueError("Unexpected Singh and Jain subset or holdout counts.")
    for variant in ("TO", "HTL"):
        out[variant + "_RF_kN"] = np.nanmean(held[variant][mask], axis=1)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rc", type=Path, required=True, help="Original RC workbook")
    parser.add_argument("--sfrc", type=Path, required=True, help="Original SFRC workbook")
    parser.add_argument("--out", type=Path, help="Output CSV file. Defaults to standard output.")
    args = parser.parse_args()
    if args.out and args.out.resolve() in {args.rc.resolve(), args.sfrc.resolve()}:
        parser.error("Choose an output separate from the input workbooks.")
    reproduce(args.rc, args.sfrc).to_csv(args.out or sys.stdout, index=False)
