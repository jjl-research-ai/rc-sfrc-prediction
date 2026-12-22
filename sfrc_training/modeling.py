"""SFRC fits shared by the evaluation and the final prediction models."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from threadpoolctl import threadpool_limits

from rc_sfrc.preprocessing import BASE, FIBER, TENSILE, sha
from rc_sfrc.settings import TARGET_FAMILIES


def seed(*parts):
    text = "|".join(map(str, parts)).encode()
    return int(hashlib.sha256(text).hexdigest()[:8], 16) % (2**31 - 1)


def feature_names(group, variant):
    if group not in ("Group1", "Group2") or variant not in ("TO", "HTL"):
        raise ValueError("Unknown group or transfer option.")
    return (BASE + FIBER + (TENSILE if group == "Group2" else [])
            + (["source_pred"] if variant == "HTL" else []))


def estimator(family, state):
    if family == "GBT":
        return HistGradientBoostingRegressor(random_state=state, early_stopping="auto")
    if family == "XGB":
        # Data validation and RF-only checks can run before installing XGBoost.
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=state, n_jobs=1)
    constructor = {"ET": ExtraTreesRegressor, "RF": RandomForestRegressor}[family]
    return constructor(random_state=state, n_jobs=1)


def fit_selected(X, y, family, folds, rs, grid, *, inner_key="inner_estimator"):
    """Rank by mean validation R², then by lower mean RMSE, then grid order."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite training values.")
    records, order = [], []
    with threadpool_limits(limits=1):
        for cid, params in enumerate(grid):
            r2s, rmses = [], []
            for j, (it, iv) in enumerate(folds):
                state = seed(rs, inner_key, j)
                fit = estimator(family, state).set_params(**params)
                fit.fit(X[it], y[it])
                pred = np.asarray(fit.predict(X[iv]), dtype=float)
                score = float(r2_score(y[iv], pred, force_finite=False))
                error = float(np.sqrt(np.mean((pred - y[iv])**2)))
                if not np.isfinite([score, error]).all():
                    raise ValueError(f"{family}, candidate {cid}, fold {j}: undefined validation score.")
                r2s.append(score)
                rmses.append(error)
                records.append(dict(candidate_id=cid, inner_fold=j, inner_validation_R2=score,
                                    inner_validation_RMSE=error, inner_estimator_seed=state,
                                    inner_n_train=len(it), inner_n_validation=len(iv)))
            order.append((-float(np.mean(r2s)), float(np.mean(rmses)), cid))
        winner = min(order)[2]
        model = estimator(family, rs).set_params(**grid[winner])
        model.fit(X, y)
    return model, winner, records


def deployment_folds(d, cfg, method):
    """Folds for tuning the final all-data model. Kept separate from holdouts."""
    if len(d) < 10:
        raise ValueError("SFRC deployment needs at least 10 rows for five validation folds.")
    keys = d.get("Study_Key")
    group_cv = method == "study" or (method == "auto" and keys is not None)
    if group_cv:
        if keys is None or keys.nunique() < 5:
            raise ValueError("Grouped deployment needs at least five studies. Supply Study_Key or "
                             "explicitly choose --deployment-cv random for specimen-level CV.")
        cv = GroupKFold(5, shuffle=True, random_state=seed(cfg["seed"], "deployment_groupcv"))
        folds = list(cv.split(d, groups=keys))
    else:
        cv = KFold(5, shuffle=True, random_state=seed(cfg["seed"], "deployment_randomcv"))
        folds = list(cv.split(d))
    for j, (tr, va) in enumerate(folds):
        for target in cfg["targets"]:
            if d.iloc[va][target].nunique() < 2 or d.iloc[tr][target].nunique() < 2:
                raise ValueError(f"SFRC deployment fold {j} has insufficient variation in {target}. "
                                 "Check rows and study sizes, or change the split seed.")
    return folds, "study" if group_cv else "random"


def _fit_final(d, cfg, folds, mode, dest, input_hash, locks, case):
    target, group, family, variant = case
    rs = seed(cfg["seed"], "all_data_refit", target, group, family)
    names = feature_names(group, variant)
    columns = ["__source_" + target if c == "source_pred" else c for c in names]
    grid = cfg["candidates"][family]
    model, winner, rows = fit_selected(d[columns].to_numpy(float), d[target].to_numpy(float),
                                       family, folds, rs, grid, inner_key="inner")
    ctx = dict(target=target, group=group, family=family, variant=variant,
               n_train=len(d), selected_candidate=winner, estimator_seed=rs,
               deployment_cv=mode, selected_parameters=json.dumps(grid[winner], sort_keys=True),
               source_family=locks["selected_families"][target] if variant == "HTL" else "",
               scope="All SFRC rows used for the final fit. Assess performance on held-out rows.")
    snap = dict(model=model, features=names, context=ctx, parameters=model.get_params(),
                input_sha256=input_hash, source_sha256=locks["models"][target],
                training_domain={c: {"min": float(d[c].min()), "max": float(d[c].max())}
                                 for c in BASE + FIBER})
    path = dest / "models" / f"{group}_{target}_{variant}_{family}.joblib"
    joblib.dump(snap, path, compress=3)
    return path.name, sha(path), ctx, [dict(**ctx, **row) for row in rows]


def deploy(d, cfg, out, folds, mode, lock):
    dest = Path(out) / "deployment"
    (dest / "models").mkdir(parents=True, exist_ok=False)
    ids = d[["Record_ID"]].copy()
    ids["fold"] = -1
    for j, (_, v) in enumerate(folds):
        ids.iloc[v, 1] = j
    ids.to_csv(dest / "selection_folds.csv", index=False)
    source_hash = sha(Path(out) / "input/frozen_model_inputs.csv")
    cases = list(itertools.product(cfg["targets"], cfg["groups"], TARGET_FAMILIES, ("TO", "HTL")))
    hashes, choices, scores = {}, [], []
    with joblib.parallel_config(backend="loky", inner_max_num_threads=1):
        results = joblib.Parallel(n_jobs=cfg["workers"], return_as="generator")(
            joblib.delayed(_fit_final)(d, cfg, folds, mode, dest, source_hash, lock, case)
            for case in cases)
        for i, (name, digest, ctx, rows) in enumerate(results, 1):
            hashes[name] = digest
            choices.append(ctx)
            scores.extend(rows)
            if i % 4 == 0 or i == len(cases):
                print(f"Deployment models saved: {i}/{len(cases)}", flush=True)
    pd.DataFrame(choices).to_csv(dest / "selected_models.csv", index=False)
    pd.DataFrame(scores).to_csv(dest / "selection_cv_scores.csv", index=False)
    (dest / "model_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n", encoding="utf-8")
