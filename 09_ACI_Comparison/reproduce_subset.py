"""Group 2, full training availability, 25 random splits, shear capacity.

Run with --help for inputs. The independent engine applies to this dense study
grid only. The native engine uses the XGBRegressor implementation in the training code.
"""
import argparse
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rc", type=Path, required=True, help="RC v1.1 workbook")
    p.add_argument("--sfrc", type=Path, required=True, help="SFRC v1.1 workbook")
    # Also support the original two-folder distribution.
    root = HERE.parent
    code = root if (root / "sfrc_training/fixed_test_25.json").is_file() else root / "08_Model_Code"
    p.add_argument("--model-code", type=Path, default=code,
                   help="Study code directory (defaults to the repository root)")
    p.add_argument("--engine", choices=["independent", "native"], default="independent")
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    return p.parse_args()


def independent_estimator(temp):
    """Compile the small-sample dense tree routine. No shared binary is shipped."""
    path = Path(temp) / "dense_boost.so"
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-shared",
                    "-fPIC", "-ffp-contract=off", str(HERE / "dense_boost.cpp"),
                    "-o", str(path)], check=True)
    lib = ctypes.CDLL(str(path))
    ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    lib.dense_fit.argtypes = [ctypes.c_int] * 5 + [ctypes.c_double, ptr, ptr, ptr]
    lib.dense_fit.restype = ctypes.c_int

    class Dense:
        # No subsampling is present. The estimator seed does not affect this grid.
        def set_params(self, *, max_depth=6, learning_rate=0.3, n_estimators=100):
            self.settings = max_depth, n_estimators, learning_rate
            return self

        def fit(self, X, y):
            self.train = np.ascontiguousarray(X, dtype=np.float32)
            self.y = np.ascontiguousarray(y, dtype=np.float32)
            if self.y.shape != (len(X),) or not np.isfinite(self.y).all():
                raise ValueError("Missing or misaligned training responses.")
            return self

        def predict(self, X):
            # The C++ routine reads the training labels only. It uses each
            # tree to score the holdout as soon as that tree has been built.
            combined = np.ascontiguousarray(np.vstack([self.train, X]), dtype=np.float32)
            if not np.isfinite(combined).all():
                raise ValueError("This dense routine does not support missing features.")
            predictions = np.empty(len(combined), dtype=np.float32)
            code = lib.dense_fit(len(self.train), len(X), combined.shape[1],
                                 *self.settings, combined, self.y, predictions)
            if code:
                raise ValueError("Rows, columns or parameters exceed the study grid.")
            return predictions[len(self.train):].astype(float)

    def estimator(family, state):
        if family != "XGB":
            raise ValueError("The independent implementation supports XGB only.")
        return Dense()

    return estimator


def study_inputs(args):
    from rc_sfrc.preprocessing import BASE, sha
    from rc_training.train_rc_cei import REFIT_SEEDS
    from sfrc_training.inputs import read_beams, read_frozen
    from sfrc_training.zenodo import DIGESTS, RC_FILE, SFRC_FILE

    for path, name in [(args.rc, RC_FILE), (args.sfrc, SFRC_FILE)]:
        if sha(path) != DIGESTS[name]:
            raise ValueError(f"Input differs from the original study file {name}.")
    rc = read_beams(args.rc, "RC")
    raw = pd.read_excel(args.sfrc, sheet_name="Data", engine="openpyxl")
    raw = raw.rename(columns={"Lf_over_Df_reported": "AR"})
    # The random specimen split ignores study names. It preserves workbook order.
    measured = raw.map(lambda x: "" if pd.isna(x) else str(x).strip())
    frame = read_beams(None, "SFRC", measurements=measured)
    if len(rc) != 794 or len(frame) != 227:
        raise AssertionError("Unexpected study sizes.")
    # Use the source family already selected for Vu in Table C1a.
    et = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(
        n_estimators=100, max_features=1.0, n_jobs=1, random_state=REFIT_SEEDS["Vu_kN"]))
    et.fit(rc[BASE], rc.Vu_kN)
    frame["__source_Vu_kN"] = et.predict(frame[BASE])
    # The study code reads prepared features back through the pandas CSV parser.
    df = read_frozen(io.StringIO(frame.to_csv(index=False, lineterminator="\n")))
    if not df.Record_ID.equals(raw.Record_ID):
        raise AssertionError("Workbook row order changed.")
    return raw, df


def evaluate(df, cfg):
    from sfrc_training.evaluation import _fit_pair, partition, evaluation_seed
    variants = ("TO", "HTL")
    pred = {k: np.full((len(df), cfg["repeats"]), np.nan) for k in variants}
    detail = []
    grid = cfg["candidates"]["XGB"]
    args = ("Vu_kN", "Group2", "XGB")
    for i in range(cfg["repeats"]):
        _, tr, te, folds, _ = partition(df, "random", i, 1.0, cfg)
        if (len(tr), len(te), len(folds)) != (159, 68, 3) or np.intersect1d(tr, te).size:
            raise AssertionError("Unexpected partition.")
        seed = evaluation_seed(cfg, "random", i, 1.0, "Vu_kN")
        result = _fit_pair(df, *args, tr, te, folds, seed, grid)[-1]
        for name, values, _, stats in result:
            pred[name][te, i] = values
            detail.append(dict(split=i, model=name, candidate=stats["selected_candidate"],
                               RMSE_kN=stats["RMSE"], MAE_kN=stats["MAE"], R2=stats["R2"]))
    return pred, pd.DataFrame(detail)


def export(raw, pred, detail, args):
    subset = raw.Reference_ID.eq("SFRC-R012")
    records = raw.loc[subset, ["Record_ID", "Specimen_ID", "Vu_kN"]].reset_index(drop=True)
    if records.Record_ID.tolist() != [f"SFRC-{i:04d}" for i in range(66, 90)]:
        raise AssertionError("Unexpected Singh and Jain specimen IDs.")
    records["n_test"] = np.isfinite(pred["HTL"][subset]).sum(axis=1)
    summaries = []
    for variant, matrix in pred.items():
        test = records.Vu_kN.to_numpy(float)
        p = np.nanmean(matrix[subset], axis=1)
        records[variant + "_XGB_kN"] = p
        errors = p - test
        ratio = test / p
        summaries.append(dict(engine=args.engine, variant=variant, n=len(test),
                              R2=1 - np.mean(errors**2) / np.var(test),
                              RMSE_kN=np.sqrt(np.mean(errors**2)), MAE_kN=np.mean(abs(errors)),
                              mean_test_to_pred=ratio.mean(),
                              COV_pct=100 * ratio.std(ddof=1) / ratio.mean(),
                              n_test_below_pred=int((test < p).sum())))
    summary = pd.DataFrame(summaries)
    args.out.mkdir(parents=True, exist_ok=False)
    records.to_csv(args.out / "singh_jain_predictions.csv", index=False)
    summary.to_csv(args.out / "singh_jain_metrics.csv", index=False)
    detail.to_csv(args.out / "random_split_metrics.csv", index=False)
    print(summary.to_string(index=False))


def main():
    args = parse_args()
    if args.out.exists():
        raise FileExistsError("Please select a new output directory.")
    code = args.model_code.resolve()
    sys.path.insert(0, str(code))
    from sfrc_training import modeling
    cfg = json.loads((code / "sfrc_training/fixed_test_25.json").read_text(encoding="utf-8"))
    raw, df = study_inputs(args)
    with tempfile.TemporaryDirectory() as tmp:
        original = modeling.estimator
        try:
            if args.engine == "independent":
                modeling.estimator = independent_estimator(tmp)
            else:
                import xgboost
                print("Native XGBoost version", xgboost.__version__)
            pred, detail = evaluate(df, cfg)
        finally:
            modeling.estimator = original
    from check_tables import verify
    verify(df, pred["TO"], pred["HTL"])
    export(raw, pred, detail, args)


if __name__ == "__main__":
    main()
