"""Export Tree SHAP values and importance for one full-pool random SFRC holdout.

Use a trusted, completed train.py run. Four HTL-XGB fits explain the same test
specimens. The locked RC nominal-strength model is explained separately.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from rc_sfrc.io import write_predictions
from rc_sfrc.prediction import GROUPS, TARGETS, UNITS, rc_reference_columns, source_model
from rc_sfrc.preprocessing import BASE, sha
from sfrc_training.evaluation import (evaluation_matrix, evaluation_seed, partition,
                                      validate_evaluation)
from sfrc_training.modeling import feature_names, fit_selected

RC_TARGET = "tau_u_MPa"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    # Recover the exact floating-point inputs used during fitting and keep literal IDs.
    return pd.read_csv(path, dtype={"Record_ID": str, "Study_Key": str},
                       keep_default_na=False, float_precision="round_trip")


def load_run(run):
    marker = read_json(run / "complete.json")
    config = run / "run_config.json"
    frozen = run / "input/frozen_model_inputs.csv"
    if marker["state"] != "COMPLETE" or sha(config) != marker["run_config_sha256"]:
        raise ValueError("Incomplete run or changed run configuration.")
    cfg = read_json(config)
    if sha(frozen) != cfg["normalized_input_sha256"]:
        raise ValueError("The frozen SFRC input file has changed.")
    lock = read_json(run / "input/source_lock.json")
    if (sha(run / "source_selection/selection_lock.json") != lock["selection_lock_sha256"]
            or lock["selected_families"] != cfg["source_families"]):
        raise ValueError("This source lock does not match the SFRC run.")
    if cfg.get("frozen_csv_parser") == "pandas_default":
        from sfrc_training.inputs import read_frozen
        return cfg, read_frozen(frozen)
    return cfg, read_rows(frozen)


def importance(names, phi):
    """Normalize within a single fitted model. The intercept is never a feature."""
    means = np.abs(phi).mean(axis=0)
    peak = means.max()
    result = pd.DataFrame({"feature": names, "mean_abs_shap": means,
                           "normalized_importance": means / peak if peak else np.zeros_like(means)})
    result["rank"] = result.mean_abs_shap.rank(ascending=False, method="min").astype(int)
    return result.sort_values("rank", kind="stable")


def explain(model, x, predictions, ids, names, context):
    """Raw regression units. Verify every row against the original prediction path."""
    import shap

    x = np.asarray(x, dtype=float)
    pred = np.asarray(predictions, dtype=float)
    if x.shape != (len(ids), len(names)) or not np.isfinite(x).all():
        raise ValueError("Invalid explanation matrix or feature order.")
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent",
                                   model_output="raw")
    result = explainer(x, check_additivity=True)
    phi = np.asarray(result.values, dtype=float)
    base = np.asarray(result.base_values, dtype=float).reshape(-1)
    if (phi.shape != x.shape or base.shape != (len(x),) or pred.shape != base.shape
            or not all(np.isfinite(a).all() for a in (phi, base, pred))):
        raise ValueError("Expected finite single-response SHAP values and predictions.")
    # XGBoost accumulates contributions in single precision. Allow for cancellation.
    residual = np.abs(base + phi.sum(axis=1) - pred)
    scale = 1 + np.abs(base) + np.abs(phi).sum(axis=1)
    if np.any(residual > 2e-5 * scale):
        raise ValueError("SHAP base value and contributions do not reconstruct predictions.")
    context = dict(context, n_explained=len(x), output_unit=UNITS[context["target"]])
    values = pd.DataFrame(dict(
        Record_ID=np.repeat(np.asarray(ids), len(names)), feature=np.tile(names, len(x)),
        feature_value=x.ravel(), shap_value=phi.ravel(),
        base_value=np.repeat(base, len(names)), predicted=np.repeat(pred, len(names))))
    return values.assign(**context), importance(names, phi).assign(**context)


def source_explanation(run, test, sample, repeat):
    pipeline, lock = source_model(RC_TARGET, root=run)
    family = lock["selected_families"][RC_TARGET]
    if sample == "rc":
        path = run / "data/RC.csv"
        if not path.is_file() or sha(path) != lock.get("rc_data_sha256"):
            raise ValueError("The matching data/RC.csv is required. To explain the locked RC model "
                             "on the SFRC test rows instead, use --source-sample sfrc-test.")
        rows = rc_reference_columns(read_rows(path))
    else:
        rows = test
    # The locked pipeline first imputes the five RC inputs, without changing their order.
    inputs = rows[BASE]
    x = pipeline[:-1].transform(inputs)
    pred = pipeline.predict(inputs)
    if sample == "sfrc-test" and not np.allclose(pred, rows["__source_" + RC_TARGET]):
        raise ValueError("RC predictions differ from the frozen nominal-strength input.")
    context = dict(sample="RC_fit" if sample == "rc" else "SFRC_test", model="RC-" + family,
                   source_family=family, group="RC", target=RC_TARGET,
                   split_mode="" if sample == "rc" else "random",
                   repeat="" if sample == "rc" else repeat, availability="")
    return explain(pipeline[-1], x, pred, rows.Record_ID, BASE, context)


def recorded_predictions(run, cfg, repeat):
    """Read only the relevant rows of a potentially large, compressed evaluation."""
    if not (cfg["evaluation_requested"] and "random" in cfg["split_modes"]
            and 1.0 in cfg["availabilities"]):
        return None
    columns = ["split_mode", "repeat", "availability", "model", "group", "target", "Record_ID", "predicted"]
    path = run / "tables/heldout_predictions.csv.gz"
    with pd.read_csv(path, usecols=columns, chunksize=50000, dtype={"Record_ID": str},
                     float_precision="round_trip", keep_default_na=False) as chunks:
        selected = [d.loc[(d.split_mode == "random") & (d["repeat"] == repeat)
                          & (d.availability == 1.0) & (d.model == "HTL-XGB")] for d in chunks]
    return pd.concat(selected).set_index(["group", "target", "Record_ID"], verify_integrity=True).predicted


def verify_holdout(records, group, target, ids, predicted):
    saved = records.xs((group, target), level=("group", "target"))
    if (len(saved) != len(ids) or not np.allclose(saved.reindex(ids).to_numpy(), predicted,
                                                  rtol=1e-6, atol=1e-7)):
        raise ValueError(f"{group} {target}: test IDs or predictions differ from the saved evaluation.")


def export(run, out, repeat, source_sample):
    if out.exists():
        raise ValueError(f"{out} already exists. Choose a new output folder.")
    cfg, rows = load_run(run)
    scope = ("random", repeat, 1.0)
    validate_evaluation(rows, dict(cfg, split_modes=["random"], availabilities=[1.0]), only_repeat=repeat)
    _, train, test, folds, signature = partition(rows, *scope, cfg)
    heldout = rows.iloc[test]
    saved = recorded_predictions(run, cfg, repeat)
    print(f"Random repeat {repeat}: {len(train)} training and {len(test)} held-out SFRC rows.")
    fits = []
    results = [source_explanation(run, heldout, source_sample, repeat)]
    grid = cfg["candidates"]["XGB"]
    for target in TARGETS:
        rs = evaluation_seed(cfg, *scope, target)
        for group in GROUPS:
            names = feature_names(group, "HTL")
            x = evaluation_matrix(rows, target, group, "HTL")
            y = rows[target].to_numpy(float)
            model, winner, _ = fit_selected(x[train], y[train], "XGB", folds, rs, grid)
            pred = model.predict(x[test])
            if saved is not None:
                verify_holdout(saved, group, target, heldout.Record_ID, pred)
            context = dict(sample="SFRC_test", model="HTL-XGB", source_family=cfg["source_families"][target],
                           group=group, target=target, split_mode="random", repeat=repeat, availability=1.0)
            results.append(explain(model, x[test], pred, heldout.Record_ID, names, context))
            fits.append(dict(group=group, target=target, estimator_seed=rs,
                             selected_candidate=winner, parameters=grid[winner]))
    import shap
    metadata = dict(method="TreeExplainer", shap_version=shap.__version__,
                    feature_perturbation="tree_path_dependent", model_output="raw",
                    run_config_sha256=sha(run / "run_config.json"), seed=cfg["seed"],
                    split_mode="random", repeat=repeat, availability=1.0,
                    n_train=len(train), n_test=len(test), inner_split_hash=signature,
                    verified_against_saved_holdout=saved is not None, target_fits=fits,
                    source_sample=source_sample, synthetic_example=cfg["synthetic_example"])
    # Do not publish partial calculations when a fit or an additivity check fails.
    out.mkdir(parents=True, exist_ok=False)
    values, summaries = zip(*results)
    write_predictions(pd.concat(values, ignore_index=True), out / "shap_values.csv")
    write_predictions(pd.concat(summaries, ignore_index=True), out / "feature_importance.csv")
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved SHAP values, feature importance and analysis settings in {out}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="trusted, completed SFRC run from train.py")
    parser.add_argument("--out", required=True, type=Path, help="new directory for the two CSVs and metadata")
    parser.add_argument("--repeat", type=int, default=0, help="zero-based random repeat (default 0)")
    parser.add_argument("--source-sample", choices=["rc", "sfrc-test"], default="rc",
                        help="explain the RC nominal-strength model on its fitting rows (default) "
                             "or on the same SFRC holdout")
    args = parser.parse_args(argv)
    with threadpool_limits(limits=1):
        export(args.run, args.out, args.repeat, args.source_sample)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as exc:
        sys.exit(f"SHAP export stopped: {exc}")
