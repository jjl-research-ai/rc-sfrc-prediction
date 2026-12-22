"""Select RC source models by mean fold CEI, independently for each response.

Reconstruction of the recorded RC protocol (manuscript §2.1 and Appendices A, C).
Supply the recorded fold assignments by ID to preserve the original RC groups.
Only the RC specimen and assignment CSVs are read. No stored performance,
predictions, fitted models or SFRC data are inputs to selection.

Check only:
    python train_rc_cei.py --archive "recorded_inputs.zip"
    python train_rc_cei.py --rc-csv data/RC.csv --folds source_selection/tables/RC_fold_assignments.csv

To perform an independent run, append --fit --out NEW_DIRECTORY.
The resulting CV estimates describe selection, not independent test performance.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
import platform
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

FEATURES = ["b_mm", "d_mm", "a_over_d", "fc_MPa", "rho_pct"]
TARGETS = ("Vu_kN", "tau_u_MPa")
FAMILIES = ("ET", "RF", "XGB", "GBT", "LGBM")
FOLDS = tuple(range(5))
METRICS = ("R2", "RMSE", "MAE", "CEI")
MEMBERS = ("data/RC.csv", "source_selection/tables/RC_fold_assignments.csv")

# All families use the same recorded estimator seed within a response and fold.
# Source: estimator_seed column of the archived RC candidate CV log.
CV_SEEDS = {
    "Vu_kN": (1826772315, 642161802, 1361641790, 1723696410, 100200911),
    "tau_u_MPa": (1324247506, 1177115825, 1855132400, 1392932280, 1240889923),
}
# Recorded random_state of each fully fitted source, without its class label.
REFIT_SEEDS = {"Vu_kN": 1129264352, "tau_u_MPa": 20985414}
# Hashes identify the archived RC data and the exported ID-to-fold table.
# The pre-fit protocol also mentions an earlier allocation file, never read here.
ARCHIVE_HASHES = (
    "37c0545bb323eb8ca50cdf0260d6734e564428aa8aa76597988953eaf8203278",
    "70033b3b0ea6e6cffbff88ac183dbd7048140bb5190a0eec143792a71cf65c43",
)
SELECTION = {
    "candidates": list(FAMILIES),
    "primary_metric": "mean_fold_CEI",
    "CEI_definition": "(0.5*RMSE+0.5*MAE)/population_SD(validation_y)",
    "tie_breakers": ["higher mean fold R2", "family alphabetically"],
    "fold_assignment": "five supplied RC folds, aligned by Record_ID",
    "selection_scope": "response-specific RC-only CV",
    "hyperparameter_search": False,
}


def fold_metrics(y, pred):
    """Score one validation fold, using its observed response SD (divisor n)."""
    obs, est = np.asarray(y, dtype=float), np.asarray(pred, dtype=float)
    if obs.ndim != 1 or obs.shape != est.shape or len(obs) < 2:
        raise ValueError("Expected equally sized vectors of at least two observations.")
    if not (np.isfinite(obs).all() and np.isfinite(est).all()):
        raise ValueError("Nonfinite observations or predictions.")
    sd = float(np.std(obs, ddof=0))
    if np.all(obs == obs[0]) or sd <= 0 or not math.isfinite(sd):
        raise ValueError("CEI requires a positive, finite validation response SD.")
    error = est - obs
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mae = float(np.mean(np.abs(error)))
    scores = dict(R2=float(r2_score(obs, est, force_finite=False)),
                  RMSE=rmse, MAE=mae, CEI=(0.5 * rmse + 0.5 * mae) / sd)
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("Invalid validation metrics.")
    return scores


def rank_candidates(rows):
    """Reject missing or repeated folds. Rank full-precision, equal-weight means."""
    expected = set(itertools.product(TARGETS, FAMILIES, FOLDS))
    grid = {}
    for row in rows:
        key = (row["target"], row["family"], row["fold"])
        if key not in expected or key in grid:
            raise ValueError(f"Unexpected or duplicate candidate fold {key}")
        if not all(math.isfinite(row[name]) for name in METRICS):
            raise ValueError(f"Nonfinite score in {key}")
        grid[key] = row
    if expected != grid.keys():
        raise ValueError(f"Missing candidate folds: {sorted(expected - grid.keys())}")

    summary = []
    for target in TARGETS:
        candidates = []
        for family in FAMILIES:
            record = {"target": target, "family": family}
            for name in METRICS:
                values = [grid[target, family, k][name] for k in FOLDS]
                record[name + "_mean"] = math.fsum(values) / len(FOLDS)
                record[name + "_std"] = float(np.std(values, ddof=1))
            candidates.append(record)
        candidates.sort(key=lambda r: (r["CEI_mean"], -r["R2_mean"], r["family"]))
        for rank, row in enumerate(candidates, start=1):
            summary.append(dict(row, selection_rank=rank, selected=(rank == 1)))
    return summary


def candidate(family, seed):
    """Recreate the recorded constructors. Pin libraries to preserve defaults."""
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    constructors = {
        "ET": lambda: ExtraTreesRegressor(n_estimators=100, max_features=1.0,
                                          random_state=seed, n_jobs=1),
        "RF": lambda: RandomForestRegressor(n_estimators=100, max_features=1.0,
                                            random_state=seed, n_jobs=1),
        "XGB": lambda: XGBRegressor(objective="reg:squarederror",
                                     random_state=seed, n_jobs=1),
        "GBT": lambda: HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=0.1, max_iter=100,
            max_leaf_nodes=31, min_samples_leaf=20, early_stopping="auto",
            random_state=seed,
        ),
        "LGBM": lambda: LGBMRegressor(n_estimators=100, random_state=seed,
                                       n_jobs=1, verbosity=-1),
    }
    # Each new validation pipeline learns medians on its training fold only.
    return make_pipeline(SimpleImputer(strategy="median"), constructors[family]())


def read_archive(path):
    """Read a single pair of files at the ZIP root or under one common folder."""
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        roots = set()
        for name in names:
            if name.endswith(MEMBERS[0]):
                root = name[:-len(MEMBERS[0])]
                if not root or (root.endswith("/") and root.count("/") == 1
                                and root[:-1] not in ("", ".", "..", "__MACOSX")):
                    if root + MEMBERS[1] in names:
                        roots.add(root)
        if len(roots) != 1:
            raise ValueError(f"Expected one directory containing both {MEMBERS}.")
        root = roots.pop()
        if any(names.count(root + name) != 1 for name in MEMBERS):
            raise ValueError("Duplicate input file in archive.")
        return tuple(archive.read(root + name) for name in MEMBERS)


def parse_csv(blob, name, required):
    lines = io.StringIO(blob.decode("utf-8-sig"), newline="")
    header = next(csv.reader(lines), [])
    missing = set(required) - set(header)
    if missing or len(set(header)) != len(header):
        raise ValueError(f"{name}: missing {sorted(missing)} or duplicate columns.")
    lines.seek(0)
    df = pd.read_csv(lines, dtype={"Record_ID": "string", "Study_Key": "string"})
    ids = df["Record_ID"]
    if ids.isna().any() or (ids.str.strip() == "").any() or ids.duplicated().any():
        raise ValueError(f"{name}: Record_ID must be present and unique.")
    return df.set_index("Record_ID")


def check_inputs(rc_blob, fold_blob):
    """Validate IDs and partitions without generating predictions or scores."""
    rc = parse_csv(rc_blob, MEMBERS[0], ["Record_ID", *FEATURES, *TARGETS])
    ledger = parse_csv(fold_blob, MEMBERS[1], ["Record_ID", "fold"])
    if set(rc.index) != set(ledger.index):
        raise ValueError("The RC table and fold table must cover identical Record_IDs.")
    ledger = ledger.loc[rc.index]
    if "Study_Key" in rc and "Study_Key" in ledger:
        if rc.Study_Key.isna().any() or not rc.Study_Key.equals(ledger.Study_Key):
            raise ValueError("Study_Key mismatch between RC and fold tables.")
    labels = pd.to_numeric(ledger["fold"], errors="raise")
    if set(labels) != set(FOLDS):
        raise ValueError("Expected the five recorded fold labels 0 through 4.")
    if "domain" in rc and not rc["domain"].eq("RC").all():
        raise ValueError("Non-RC rows found in the input table.")
    data = rc[FEATURES + list(TARGETS)].apply(pd.to_numeric, errors="raise")
    if np.isinf(data.to_numpy(dtype=float)).any() or data[list(TARGETS)].isna().any().any():
        raise ValueError("Infinite values or missing responses in RC table.")
    for k in FOLDS:
        valid = labels == k
        if data.loc[valid, list(TARGETS)].nunique().min() < 2:
            raise ValueError(f"Insufficient response variation in validation fold {k}.")
        if data.loc[~valid, FEATURES].isna().all().any():
            raise ValueError(f"An input is missing throughout training for fold {k}.")
    return data, labels.astype(int)


def configuration(hashes):
    """Keep the complete effective candidate parameters and input provenance."""
    packages = ("numpy", "pandas", "scipy", "scikit-learn", "xgboost",
                "lightgbm", "joblib", "threadpoolctl")
    versions = {name: version(name) for name in packages}
    versions["python"] = platform.python_version()
    settings = {}
    for name in FAMILIES:
        params = candidate(name, 0).steps[-1][1].get_params(deep=False)
        # Represent XGBoost's missing-value sentinel as text in strict JSON.
        settings[name] = {k: "NaN" if isinstance(v, float) and math.isnan(v) else v
                          for k, v in params.items()}
    return {
        "origin": "Reconstruction from the archived RC protocol, fold log and estimator metadata",
        "selection": SELECTION, "features": FEATURES, "targets": list(TARGETS),
        "folds": len(FOLDS), "preprocessing": "training-fold median imputation, no scaling",
        "parameters": settings, "cv_seeds_by_fold": CV_SEEDS, "refit_seeds": REFIT_SEEDS,
        "seed_note": "The seed schedule overrides the constructor random_state placeholder.",
        "environment": versions, "SFRC_read_in_selection": False,
        "rc_data_sha256": hashes[0], "rc_fold_sha256": hashes[1],
        "matches_archived_input_bytes": tuple(hashes) == ARCHIVE_HASHES,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def evaluate(data, labels):
    """Use the same folds and estimator seeds for all families of each target."""
    scores = []
    X = data[FEATURES]
    for k in FOLDS:
        valid = labels == k
        for target in TARGETS:
            y = data[target]
            seed = CV_SEEDS[target][k]
            for family in FAMILIES:
                estimator = candidate(family, seed)
                estimator.fit(X.loc[~valid], y.loc[~valid])
                pred = estimator.predict(X.loc[valid])
                scores.append(dict(family=family, target=target, fold=k,
                                   estimator_seed=seed, n_train=int((~valid).sum()),
                                   n=int(valid.sum()), **fold_metrics(y.loc[valid], pred)))
    return scores


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_training(data, labels, protocol, out):
    """Write the lock last so an interrupted directory is never ready for use."""
    out.mkdir(parents=True, exist_ok=False)
    selection = out / "source_selection"
    tables = selection / "tables"
    tables.mkdir(parents=True)
    models = out / "models"
    models.mkdir()
    before = selection / "protocol_before_fit.json"
    write_json(before, protocol)

    with threadpool_limits(limits=1):
        scores = evaluate(data, labels)
        ranking = rank_candidates(scores)
        winners = [row for row in ranking if row["selected"]]
        fold_csv = tables / "RC_candidate_CV_metrics_by_fold.csv"
        pd.DataFrame(scores).to_csv(fold_csv, index=False)
        pd.DataFrame(ranking).to_csv(tables / "RC_candidate_CV_mean_SD.csv", index=False)
        pd.DataFrame(winners).to_csv(tables / "RC_selected_sources.csv", index=False)

        selected, model_hashes = {}, {}
        for row in winners:
            target, family = row["target"], row["family"]
            estimator = candidate(family, REFIT_SEEDS[target])
            estimator.fit(data[FEATURES], data[target])
            path = models / f"RC_locked_{target}.joblib"
            joblib.dump(estimator, path, compress=3)
            model_hashes[target] = hashlib.sha256(path.read_bytes()).hexdigest()
            selected[target] = family

    lock = {
        "state": "LOCKED", "features": FEATURES, "selected_families": selected,
        "selection_rule": protocol["selection"], "models": model_hashes,
        "rc_data_sha256": protocol["rc_data_sha256"],
        "rc_fold_sha256": protocol["rc_fold_sha256"],
        "protocol_sha256": hashlib.sha256(before.read_bytes()).hexdigest(),
        "RC_CV_metrics_sha256": hashlib.sha256(fold_csv.read_bytes()).hexdigest(),
        "SFRC_labels_used_for_selection": False, "refit_once_per_response": True,
        "CV_scope": "Model selection only. No independent test set was used.",
        "origin": protocol["origin"],
    }
    write_json(selection / "selection_lock.json", lock)
    print(f"Selected by mean fold CEI: {selected}")
    print(f"Saved models, candidate tables and selection lock under {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="ZIP containing the two RC input CSVs")
    source.add_argument("--rc-csv", type=Path, help="RC specimen table")
    parser.add_argument("--folds", type=Path, help="Recorded assignment CSV required with --rc-csv")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="Validate only (default)")
    action.add_argument("--fit", action="store_true", help="Perform five-fold selection and full RC refits")
    parser.add_argument("--out", type=Path, help="New output directory required with --fit")
    args = parser.parse_args(argv)
    if bool(args.rc_csv) != bool(args.folds):
        parser.error("--rc-csv and --folds must be used together.")
    if args.fit != bool(args.out):
        parser.error("Use --fit and --out together, or omit both for a check only.")
    if args.out and args.out.exists():
        parser.error("Choose a new output directory. Existing runs are preserved.")

    blobs = (read_archive(args.archive) if args.archive else
             (args.rc_csv.read_bytes(), args.folds.read_bytes()))
    hashes = tuple(hashlib.sha256(blob).hexdigest() for blob in blobs)
    data, labels = check_inputs(*blobs)
    protocol = configuration(hashes)
    if not protocol["matches_archived_input_bytes"]:
        print("Input bytes differ from the archive. Treat this as a separate run.", file=sys.stderr)
    else:
        print("RC and fold files match the recorded SHA-256 hashes.")
    print(f"Validated {len(data)} RC records, {len(FOLDS)} folds and {len(FAMILIES)} candidate families.")
    if args.fit:
        run_training(data, labels, protocol, args.out)
    else:
        print("Check complete. No models fitted and no performance metrics computed.")


if __name__ == "__main__":
    main()
