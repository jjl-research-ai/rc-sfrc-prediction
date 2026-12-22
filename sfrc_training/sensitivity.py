"""Fit the XGB sensitivity analyses in Supplementary Tables S28–S30.

Run from the repository root with a fresh output folder, for example
    python -m sfrc_training.sensitivity --run runs/study --data data/zenodo

Inputs are the frozen predictors from a new GitHub run, the SFRC workbook
and the recorded holdout ledger. No stored performance results enter fitting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from rc_sfrc.preprocessing import FIXED, sha
from . import evaluation as ev
from . import modeling
from .paired import _statistics

GROUP2 = ("Fixed", "Outer", "Nested")
GROUP1 = ("Original", "Refit")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    require(y.shape == p.shape and len(y) >= 2 and np.ptp(y) > 0,
            "A score needs at least two different observations and aligned predictions.")
    error = p - y
    return dict(RMSE=float(np.sqrt(np.mean(error**2))),
                R2=float(r2_score(y, p, force_finite=False)),
                MAE=float(np.mean(abs(error))))


def equations(frame):
    """Table B1. The RI multiplier uses fiber volume as a decimal.
    Codes T, M and S denote Thomas and Ramaswamy, Musmar, and modified Song–Hwang.
    The modified Song–Hwang expression uses percentage points.
    """
    fc = frame.fc_MPa.to_numpy(float)
    vf = frame.Vf_pct.to_numpy(float)
    ri = frame.AR.to_numpy(float) * vf / 100
    cube = (fc - 1.02 * ri) / (.84 + .046 * ri)
    require((cube > 0).all() and (fc - 15.12 * vf + 4.71 * vf**2 >= 0).all(),
            "Invalid square root in a candidate tensile equation.")
    candidates = {
        "fsp_MPa": {
            "T": (.63 + .288 * ri) * np.sqrt(cube) + .052 * ri,
            "M": (.6 + .4 * ri) * np.sqrt(fc),
            "S": .63 * np.sqrt(fc - 15.12 * vf + 4.71 * vf**2) + 3.01 * vf - .02 * vf**2,
        },
        "fr_MPa": {
            "Tadepalli": .625 * np.sqrt(fc) * (1 + ri),
            "Additive": .79 * np.sqrt(fc) + 4.419 * ri,
            "Thomas": (.97 + .295 * ri) * np.sqrt(cube) + 1.117 * ri,
        },
    }
    return candidates


def select_equations(d, idx, candidates, repeat, layer, log):
    """Use the measured strengths in the indicated training rows exclusively."""
    choice = {}
    for property_name, by_name in candidates.items():
        observed = d[property_name.split("_")[0] + "_observed"].to_numpy(bool)
        rows = idx[observed[idx]]
        actual = d[property_name].to_numpy(float)[rows]
        scores = {name: metrics(actual, values[rows]) for name, values in by_name.items()}
        require(all(np.isfinite(list(s.values())).all() for s in scores.values()),
                "One of the six tensile equations produced a nonfinite score.")
        best = min(scores, key=lambda key: scores[key]["RMSE"])
        choice[property_name] = best
        for name, result in scores.items():
            log.append(dict(repeat=repeat, layer=layer, property=property_name,
                            n_rows=len(idx), n_observed=len(rows), equation=name,
                            selected=name == best, **result))
    return choice


def fill_datasets(d, candidates, choice):
    result = d.copy()
    for property_name, key in choice.items():
        observed = d[property_name.split("_")[0] + "_observed"].to_numpy(bool)
        values = candidates[property_name][key]
        result.loc[~observed, property_name] = values[~observed]
        require(np.array_equal(result.loc[observed, property_name], d.loc[observed, property_name]),
                "Measured strengths changed.")
        require((result[property_name] > 0).all(), "Invalid completed strength.")
    return result


def restrict(train, test, folds, retain):
    """Intersect the original ordered indices without drawing replacement folds."""
    keep = retain[train]
    renumber = np.cumsum(keep) - 1

    def sub(indices):
        return renumber[indices[keep[indices]]]

    reduced = [(sub(it), sub(iv)) for it, iv in folds]
    train, test = train[keep], test[retain[test]]
    require(np.array_equal(np.sort(np.concatenate([v for _, v in reduced])), np.arange(len(train))),
            "The reduced inner validation folds do not partition the retained training set.")
    return train, test, reduced


def fit_nested(inner_data, outer_data, tr, folds, y, state, grid):
    """Same inner loop as public fit_selected, with a separate matrix for each fold."""
    scores, order = [], []
    for cid, params in enumerate(grid):
        r2s, errors = [], []
        for j, (it, iv) in enumerate(folds):
            inner_seed = modeling.seed(state, "inner_estimator", j)
            model = modeling.estimator("XGB", inner_seed).set_params(**params)
            xj = inner_data[j]
            model.fit(xj[tr[it]], y[tr[it]])
            prediction = np.asarray(model.predict(xj[tr[iv]]), float)
            metric = metrics(y[tr[iv]], prediction)
            r2s.append(metric["R2"])
            errors.append(metric["RMSE"])
            scores.append(dict(candidate_id=cid, inner_fold=j, inner_validation_R2=metric["R2"],
                               inner_validation_RMSE=metric["RMSE"], inner_estimator_seed=inner_seed,
                               inner_n_train=len(it), inner_n_validation=len(iv)))
        require(np.isfinite(r2s + errors).all(), "Undefined inner score.")
        order.append((-float(np.mean(r2s)), float(np.mean(errors)), cid))
    winner = min(order)[2]
    final = modeling.estimator("XGB", state).set_params(**grid[winner])
    final.fit(outer_data[tr], y[tr])
    return final, winner, scores


def _partitions(d, cfg, ledger):
    """Check the full-share random schedule before fitting the first estimator."""
    expected = cfg["repeats"] * len(d)
    require(len(ledger) == expected and not ledger.duplicated(["repeat", "Record_ID"]).any(),
            "Incomplete or duplicate sensitivity assignments.")
    for repeat in range(cfg["repeats"]):
        pool, tr, te, folds, signature = ev.partition(d, "random", repeat, 1., cfg)
        check = ledger.loc[ledger.repeat == repeat].set_index("Record_ID").reindex(d.Record_ID)
        labels = np.full(len(d), -1)
        for j, (_, iv) in enumerate(folds):
            labels[tr[iv]] = j
        require(len(pool) == len(tr) == 159 and len(te) == 68 and
                all(len(it) == 106 and len(iv) == 53 for it, iv in folds) and
                np.array_equal(check.Study_Key, d.Study_Key) and
                np.array_equal(check.outer_role == "train", np.isin(np.arange(len(d)), tr)) and
                np.array_equal(check.outer_role == "test", np.isin(np.arange(len(d)), te)) and
                np.array_equal(check.inner_validation_fold, labels) and
                (check.inner_split_hash == signature).all(),
                f"Zenodo partition mismatch in repeat {repeat}.")
        yield tr, te, folds


def _summaries(out, scores, pred, equations_log):
    """Write unrounded S28–S30 results. Differences are HTL minus TO."""
    split = equations_log.loc[equations_log.selected & (equations_log.property == "fsp_MPa")
                              & (equations_log.repeat >= 0)]
    by_repeat = split.pivot(index="repeat", columns="layer", values="equation")
    tab = pd.DataFrame({"final": by_repeat.outer,
                        "inner": by_repeat[["inner_0", "inner_1", "inner_2"]].agg("".join, axis=1)})
    for name, schemes in (("S28", GROUP2), ("S30_B", ("Scoring only", "Refit"))):
        rows = []
        for scheme in schemes:
            block = scores.loc[scores.scheme == scheme]
            ratio = float((block.n_test / block.n_train).mean())
            for metric in ("RMSE", "R2", "MAE"):
                pair = block.pivot(index="repeat", columns="variant", values=metric)
                delta = pair.HTL - pair.TO
                rows.append(dict(scheme=scheme, TO_mean=pair.TO.mean(), TO_sd=pair.TO.std(),
                                 HTL_mean=pair.HTL.mean(), HTL_sd=pair.HTL.std(),
                                 **_statistics(delta.to_numpy(), metric, ratio)))
                if scheme in GROUP2 and metric == "RMSE":
                    tab[scheme + "_TO"] = pair.TO
                    tab[scheme + "_HTL"] = pair.HTL
                    tab[scheme + "_difference"] = delta
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
    tab.to_csv(out / "S29.csv")
    rows = []
    retained = pred.loc[pred.retained & pred.scheme.isin(GROUP1)]
    for (scheme, variant), frame in retained.groupby(["scheme", "variant"]):
        means = frame.groupby("Record_ID").agg(actual=("actual", "first"), prediction=("predicted", "mean"))
        require(len(means) == pred.loc[pred.retained, "Record_ID"].nunique(),
                "A retained beam is missing a held-out prediction.")
        rows.append(dict(scheme="Scoring only" if scheme == "Original" else scheme,
                         variant=variant, n_beams=len(means), **metrics(means.actual, means.prediction)))
    pd.DataFrame(rows).to_csv(out / "S30_A.csv", index=False)


def run_sensitivity(run: Path, data: Path, out: Path):
    """Refit five protocols per repeat. Score the exclusion cohort with and without refitting."""
    with threadpool_limits(limits=1):
        return _run(Path(run), Path(data), Path(out))


def _run(run, data, out):
    cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    frozen = run / "input/frozen_model_inputs.csv"
    require(sha(frozen) == cfg["normalized_input_sha256"], "Frozen input hash mismatch.")
    ids = {"Record_ID": str, "Study_Key": str}
    # Restore unrounded derived values to check the fixed tensile completions.
    # The sensitivity protocols fit XGB only. GBT is evaluated in the main loop.
    d = pd.read_csv(frozen, float_precision="round_trip", dtype=ids)
    require(len(d) == d.Record_ID.nunique() == 227, "Expected 227 distinct SFRC beams.")
    require(cfg["seed"] == 20261017 and cfg["repeats"] == 25 and cfg["inner_folds"] == 3
            and "random" in cfg["split_modes"] and 1.0 in cfg["availabilities"]
            and "XGB" in cfg["families"] and cfg["fixed_equations"] == FIXED
            and not cfg["synthetic_example"], "The run does not use the reported schedule.")
    ledger_path = data / "outer_and_inner_assignments.csv"
    ledger = pd.read_csv(ledger_path, dtype=ids)
    ledger = ledger.loc[(ledger.split_mode == "random") & (ledger.availability == 1.0)]
    partitions = list(_partitions(d, cfg, ledger))
    workbook = data / "SFRC_Shear_Database_Public_v1.1.xlsx"
    raw = pd.read_excel(workbook, sheet_name="Data", dtype={"Record_ID": str})
    require(raw.Record_ID.equals(d.Record_ID), "The Zenodo workbook order differs.")
    for key in ("fsp", "fr"):
        col = key + "_MPa"
        measured = raw[col].notna()
        require(measured.equals(d[key + "_observed"]), "Incorrect tensile observation flags.")
        require(np.allclose(d.loc[measured, col], raw.loc[measured, col], atol=1e-10, rtol=0),
                "Measured tensile strengths differ from the workbook.")
    require(np.allclose(d.Vu_kN, raw.Vu_kN, atol=1e-10, rtol=0), "Recorded loads differ.")
    grid = cfg["candidates"]["XGB"]
    require(len(grid) == 6, "Expected six candidate settings.")
    target = "Vu_kN"
    y = d[target].to_numpy(float)
    retain = d.a_over_d.to_numpy(float) != 2.0
    require(np.array_equal(retain, raw.a_over_d.to_numpy(float) != 2.0), "Different exclusion cohort.")
    candidates = equations(d)
    eq_log, cv_log, records, predictions = [], [], [], []
    # The all-beam B1 comparison is descriptive. The fixed baseline uses the
    # published equations already applied to the frozen data, independent of B1 scores.
    select_equations(d, np.arange(len(d)), candidates, -1, "fixed", eq_log)
    baseline = fill_datasets(d, candidates, {"fsp_MPa": "T", "fr_MPa": "Tadepalli"})
    require(np.array_equal(baseline[["fsp_MPa", "fr_MPa"]], d[["fsp_MPa", "fr_MPa"]]),
            "Fixed tensile completions differ from the frozen input.")
    out.mkdir(parents=True, exist_ok=False)
    for repeat, (tr, te, folds) in enumerate(partitions):
        rs = ev.evaluation_seed(cfg, "random", repeat, 1., target)
        outer = select_equations(d, tr, candidates, repeat, "outer", eq_log)
        inner = [select_equations(d, tr[it], candidates, repeat, f"inner_{j}", eq_log)
                 for j, (it, _) in enumerate(folds)]
        outer_frame = fill_datasets(d, candidates, outer)
        inner_frames = [fill_datasets(d, candidates, choice) for choice in inner]
        for scheme in GROUP2 + GROUP1:
            group = "Group2" if scheme in GROUP2 else "Group1"
            train, test, cv = restrict(tr, te, folds, retain) if scheme == "Refit" else (tr, te, folds)
            frame = outer_frame if scheme in {"Outer", "Nested"} else d
            for variant in ("TO", "HTL"):
                def matrix(sample):
                    arrays = {k: sample[k].to_numpy() for k in sample}
                    return ev.evaluation_matrix(arrays, target, group, variant)

                X = matrix(frame)
                if scheme == "Nested":
                    model, winner, scores = fit_nested([matrix(f) for f in inner_frames],
                                                      X, train, cv, y, rs, grid)
                else:
                    model, winner, scores = modeling.fit_selected(X[train], y[train], "XGB", cv, rs, grid)
                yp = np.asarray(model.predict(X[test]), float)
                key = dict(repeat=repeat, group=group, scheme=scheme, variant=variant)
                cv_log.extend({**key, **row} for row in scores)
                context = dict(**key, estimator_seed=rs, n_train=len(train), n_test=len(test),
                               setting=winner+1)
                records.append(dict(**context, **metrics(y[test], yp)))
                predictions.extend(dict(**key, Record_ID=d.Record_ID.iloc[i], actual=y[i],
                                        predicted=p, retained=bool(retain[i])) for i, p in zip(test, yp))
                if scheme == "Original":
                    keep = retain[test]
                    records.append(dict(**{**context, "scheme": "Scoring only", "n_test": int(keep.sum())},
                                        **metrics(y[test][keep], yp[keep])))
        print(f"S28–S30 sensitivity refits completed {repeat + 1}/{len(partitions)}", flush=True)
    require(len(cv_log) == 4500 and len(records) == 300, "Incomplete repeat grid.")
    for name, rows in [("equation_selection.csv", eq_log), ("metrics.csv", records),
                       ("inner_scores.csv", cv_log), ("predictions.csv.gz", predictions)]:
        pd.DataFrame(rows).to_csv(out / name, index=False)
    _summaries(out, pd.DataFrame(records), pd.DataFrame(predictions), pd.DataFrame(eq_log))
    n_final = sum(r["scheme"] != "Scoring only" for r in records)
    n_baseline = sum(r["scheme"] in ("Fixed", "Original") for r in records + cv_log)
    n_fits = len(cv_log) + n_final
    info = dict(base_seed=cfg["seed"], fits=n_fits, final_models=n_final, candidate_fits=len(cv_log),
                additional_sensitivity_fits=n_fits - n_baseline, baseline_fits=n_baseline,
                predictions=len(predictions), input_sha256=sha(frozen), workbook_sha256=sha(workbook),
                ledger_sha256=sha(ledger_path), modeling_sha256=sha(modeling.__file__),
                evaluation_sha256=sha(ev.__file__), helper_sha256=sha(__file__),
                candidate_numbering="1 through 6, as in Table C3")
    (out / "refit_summary.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="GitHub study run")
    parser.add_argument("--data", type=Path, required=True, help="Local Zenodo directory")
    parser.add_argument("--out", type=Path, help="New results folder (default RUN/sensitivity)")
    args = parser.parse_args()
    try:
        summary = run_sensitivity(args.run, args.data, args.out or args.run / "sensitivity")
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
