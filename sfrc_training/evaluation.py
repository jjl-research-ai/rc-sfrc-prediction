"""Repeated SFRC holdouts. RC predictions must come from fixed RC-only models."""
from contextlib import ExitStack
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import monotonic

from joblib import Parallel, delayed, parallel_config
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import GroupKFold, KFold
from threadpoolctl import threadpool_limits

from .modeling import feature_names, fit_selected, seed


def _outer(df, mode, repeat, cfg):
    """Match the recorded random draw or nearest study-prefix cut."""
    size = len(df)
    share = cfg["training_pool_share"]
    rng = np.random.default_rng(seed(cfg["seed"], mode, repeat, "schedule"))
    if mode == "random":
        order = rng.permutation(size)
        cut = max(2, min(size - 2, round(size * share)))
        return order[:cut], order[cut:]
    if mode != "study":
        raise ValueError(f"Unsupported split mode: {mode}")
    if "Study_Key" not in df or df.Study_Key.isna().any() or df.Study_Key.nunique() < 3:
        raise ValueError("Study holdouts need Study_Key for every SFRC row and at least "
                         "three studies. Supply study identifiers or use random holdouts.")
    studies = rng.permutation(sorted(df.Study_Key.unique()))
    sizes = df.Study_Key.value_counts().reindex(studies).to_numpy()
    cut = int(np.argmin(abs(sizes.cumsum()[:-1] - share * size))) + 1
    in_pool = df.Study_Key.isin(studies[:cut]).to_numpy()
    return np.flatnonzero(in_pool), np.flatnonzero(~in_pool)


def partition(df, mode, repeat, fraction, cfg):
    """Return position indices. Each inner pair indexes the training subset locally."""
    fraction = float(fraction)
    pool, test = _outer(df, mode, repeat, cfg)
    order_seed = seed(cfg["seed"], "fixed_test_training_order", mode, repeat)
    order = np.random.default_rng(order_seed).permutation(pool)
    train = order[:max(3, round(len(pool) * fraction))]
    inner_seed = seed(cfg["seed"], "fixed_test_inner", mode, repeat, fraction)
    k = cfg["inner_folds"]
    if mode == "study":
        groups = df.Study_Key.to_numpy()[train]
        k = min(k, len(np.unique(groups)))
        if k < 2:
            raise ValueError(f"Study repeat {repeat}, availability {fraction:g} has fewer "
                             "than two training studies. Increase the share or add studies.")
    if len(train) < 2 * k:
        raise ValueError(f"{mode} repeat {repeat}, availability {fraction:g} has {len(train)} "
                         f"training rows. Each of {k} validation folds needs at least two. "
                         "Use larger training shares or supply more SFRC rows.")
    if mode == "study":
        folds = list(GroupKFold(k, shuffle=True, random_state=inner_seed).split(train, groups=groups))
    else:
        folds = list(KFold(k, shuffle=True, random_state=inner_seed).split(train))
    identifiers = df.Record_ID.astype(str).to_numpy()[train]
    pairs = [[sorted(identifiers[it]), sorted(identifiers[iv])] for it, iv in folds]
    signature = sha256(json.dumps(pairs).encode()).hexdigest()
    return pool, train, test, folds, signature


def _check_variation(values, target, context):
    if len(values) < 2 or not np.isfinite(values).all() or np.ptp(values) <= 0:
        raise ValueError(f"{context}: {target} needs at least two finite, distinct values "
                         "to compute R². Inspect the data and study sizes or use larger "
                         "training shares for inner validation.")


def validate_evaluation(df, cfg, *, only_repeat=None):
    """Check the planned splits, or just one repeat when explaining a single fit."""
    shares = cfg["availabilities"]
    if (cfg["repeats"] < 1 or not cfg["split_modes"] or cfg["inner_folds"] < 2
            or not 0 < cfg["training_pool_share"] < 1):
        raise ValueError("Provide at least one split and repeat, a pool share in (0, 1) "
                         "and at least two inner folds.")
    if not shares or list(shares) != sorted(set(shares)) or not 0 < min(shares) <= max(shares) <= 1:
        raise ValueError("Training shares must be unique, increasing fractions in (0, 1].")
    if df.Record_ID.isna().any() or not df.Record_ID.astype(str).is_unique:
        raise ValueError("Every SFRC Record_ID must be present and unique.")
    responses = {t: df[t].to_numpy(dtype=float) for t in cfg["targets"]}
    repeats = range(cfg["repeats"])
    if only_repeat is not None:
        if only_repeat not in repeats:
            raise ValueError(f"Choose a repeat from 0 to {cfg['repeats'] - 1}.")
        repeats = [only_repeat]
    for mode, rep in product(cfg["split_modes"], repeats):
        previous = np.empty(0, dtype=int)
        reference = None
        for share in shares:
            label = f"{mode} repeat {rep}, availability {share:g}"
            pool, tr, te, folds, _ = partition(df, mode, rep, share, cfg)
            if len(np.union1d(pool, te)) != len(df) or np.intersect1d(pool, te).size:
                raise ValueError(f"{label}: outer partition is incomplete or overlapping.")
            if reference is not None and not np.array_equal(te, reference):
                raise ValueError(f"{label}: test set changed across training shares.")
            if not np.array_equal(previous, tr[:len(previous)]) or not np.isin(tr, pool).all():
                raise ValueError(f"{label}: training subsets must be nested in the same pool.")
            reference, previous = te, tr
            if mode == "study":
                studies = df.Study_Key.to_numpy()
                if np.intersect1d(studies[pool], studies[te]).size:
                    raise ValueError(f"{label}: a test study is in the training pool.")
            for name, y in responses.items():
                _check_variation(y[te], name, label + " test set")
            validation = np.concatenate([iv for _, iv in folds])
            if not np.array_equal(np.sort(validation), np.arange(len(tr))):
                raise ValueError(f"{label}: each training row must be validated exactly once.")
            for j, (it, iv) in enumerate(folds):
                if np.intersect1d(it, iv).size or len(it) + len(iv) != len(tr):
                    raise ValueError(f"{label}: invalid inner partition {j}.")
                if mode == "study" and np.intersect1d(studies[tr[it]], studies[tr[iv]]).size:
                    raise ValueError(f"{label}: shared study in inner fold {j}.")
                for name, y in responses.items():
                    _check_variation(y[tr[iv]], name, f"{label}, validation fold {j}")


def _id_hash(values):
    return sha256("|".join(sorted(values)).encode()).hexdigest()


def _metrics(actual, predicted):
    if predicted.shape != actual.shape or not np.isfinite(predicted).all():
        raise ValueError("Expected one finite prediction per held-out row.")
    err = predicted - actual
    rmse, mae = np.sqrt(np.mean(err ** 2)), np.abs(err).mean()
    valid = predicted > 0
    ratio = actual[valid] / predicted[valid]
    return dict(n=len(actual), R2=r2_score(actual, predicted, force_finite=False),
                RMSE=rmse, MAE=mae, Bias=err.mean(), CEI=(rmse + mae) / (2 * np.std(actual)),
                AP_mean=ratio.mean() if ratio.size else np.nan,
                AP_CoV=ratio.std(ddof=1) / ratio.mean() if ratio.size > 1 else np.nan,
                overprediction_rate=(err > 0).mean())


def evaluation_seed(cfg, mode, repeat, fraction, target):
    return seed(cfg["seed"], "FixedTestPrimary", mode, repeat, float(fraction), target, "target_estimator")


def evaluation_matrix(arrays, target, group, variant):
    """Use the same column order and response-specific RC value for scoring and SHAP."""
    names = feature_names(group, variant)
    columns = ["__source_" + target if f == "source_pred" else f for f in names]
    return np.column_stack([arrays[c] for c in columns]).astype(float, copy=False)


def _fit_pair(arrays, target, group, family, tr, te, folds, rs, grid):
    """Keep the same seed and folds but select each variant's own winner."""
    y = arrays[target]
    result = []
    with threadpool_limits(limits=1):
        for variant in ("TO", "HTL"):
            X = evaluation_matrix(arrays, target, group, variant)
            fitted, winner, scores = fit_selected(X[tr], y[tr], family, folds, rs, grid)
            pred = np.asarray(fitted.predict(X[te]), dtype=float)
            metrics = _metrics(y[te], pred)
            best = [s for s in scores if s["candidate_id"] == winner]
            metrics.update(selected_candidate=winner, selected_parameters=json.dumps(grid[winner], sort_keys=True),
                           selected_inner_R2=np.mean([s["inner_validation_R2"] for s in best]),
                           selected_inner_RMSE=np.mean([s["inner_validation_RMSE"] for s in best]),
                           fit_count=len(scores) + 1)
            result.append((variant, pred, scores, metrics))
    return target, group, family, rs, result


def _writer(stack, folder, name, fields):
    opener = gzip.open if name.endswith(".gz") else open
    options = {"compresslevel": 3} if name.endswith(".gz") else {}
    file = stack.enter_context(opener(folder / name, "xt", encoding="utf-8", newline="", **options))
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(fields)
    return writer


def _summary(metrics):
    names = ["split_mode", "group", "target", "availability", "family", "variant", "model"]
    measures = ["R2", "RMSE", "MAE", "Bias", "CEI", "AP_mean", "AP_CoV",
                "overprediction_rate", "n_train", "n_test", "n_training_pool", "availability_realized"]
    values = metrics.groupby(names, sort=True)[measures].agg(["mean", "std", "count"])
    values.columns = ["_".join(key) for key in values.columns]
    return values.reset_index()


def evaluate(df, cfg, out):
    """Stream paired predictions to disk and retain only split metrics and running sums."""
    validate_evaluation(df, cfg)
    groups, targets, families = cfg["groups"], cfg["targets"], cfg["families"]
    pairs = list(product(targets, groups, families))
    keep = set(targets) | {"__source_" + t for t in targets}
    for group in groups:
        keep.update(feature_names(group, "TO"))
    arrays = {c: df[c].to_numpy(dtype=float) for c in keep}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("All prepared SFRC inputs and source predictions must be finite.")
    ids = df.Record_ID.astype(str).to_numpy()
    studies = df.Study_Key.to_numpy() if "Study_Key" in df else np.full(len(df), "")
    tables = Path(out) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    workers = int(cfg.get("workers", 1))
    progress = 0
    total = len(pairs) * cfg["repeats"] * len(cfg["availabilities"]) * len(cfg["split_modes"])
    print(f"SFRC evaluation: {total} matched TO/HTL pairs, workers={workers}", flush=True)
    last = monotonic()
    metrics = []
    with ExitStack() as stack:
        if workers != 1:
            stack.enter_context(parallel_config(backend="loky", inner_max_num_threads=1))
            parallel = stack.enter_context(Parallel(n_jobs=workers, batch_size=1, return_as="generator"))
        split_cols = ["split_mode", "repeat", "availability"]
        scores_cols = ["candidate_id", "inner_fold", "inner_validation_R2", "inner_validation_RMSE",
                       "inner_estimator_seed"]
        run_cols = split_cols + ["target", "group", "family", "variant", "model"]
        beam_cols = ["Record_ID", "Study_Key", "actual", "predicted"]
        seeds = _writer(stack, tables, "split_seed_schedule.csv", split_cols +
                        ["outer_permutation_seed", "nested_training_order_seed", "inner_partition_seed"])
        roles = _writer(stack, tables, "outer_and_inner_assignments.csv.gz", split_cols +
                        ["Record_ID", "Study_Key", "outer_role", "inner_validation_fold", "inner_split_hash"])
        inner = _writer(stack, tables, "inner_validation_scores.csv", run_cols + scores_cols +
                        ["inner_n_train", "inner_n_validation", "candidate_parameters"])
        held = _writer(stack, tables, "heldout_predictions.csv.gz", run_cols + beam_cols + ["source_pred"])
        average = _writer(stack, tables, "OOS_averaged_predictions_DIAGNOSTIC.csv.gz",
                          ["split_mode", "availability", "target", "group", "family", "variant", "model"] +
                          beam_cols + ["residual", "n_heldout_predictions", "n_total"])
        for mode, a in product(cfg["split_modes"], cfg["availabilities"]):
            a = float(a)
            counts = np.zeros(len(df), dtype=int)
            sums = {}
            for rep in range(cfg["repeats"]):
                scope = (mode, rep, a)
                pool, tr, te, folds, signature = partition(df, *scope, cfg)
                counts[te] += 1
                hashes = dict(train_hash=_id_hash(ids[tr]), test_hash=_id_hash(ids[te]),
                              pool_hash=_id_hash(ids[pool]))
                seeds.writerow((*scope, seed(cfg["seed"], mode, rep, "schedule"),
                                seed(cfg["seed"], "fixed_test_training_order", mode, rep),
                                seed(cfg["seed"], "fixed_test_inner", *scope)))
                outer = np.full(len(df), "unused_training_pool", dtype=object)
                outer[tr], outer[te] = "train", "test"
                labels = np.full(len(df), -1, dtype=int)
                for j, (_, iv) in enumerate(folds):
                    labels[tr[iv]] = j
                roles.writerows((*scope, ids[i], studies[i], outer[i], labels[i], signature)
                                for i in range(len(df)))
                jobs = ((arrays, t, g, f, tr, te, folds,
                         evaluation_seed(cfg, *scope, t),
                         cfg["candidates"][f]) for t, g, f in pairs)
                results = ((_fit_pair(*args) for args in jobs) if workers == 1 else
                           parallel(delayed(_fit_pair)(*args) for args in jobs))
                for t, g, f, rs, outputs in results:
                    for variant, pred, scores, stats in outputs:
                        key = (t, g, f, variant, f"{variant}-{f}")
                        run = (*scope, *key)
                        if key not in sums:
                            sums[key] = np.zeros(len(df))
                        sums[key][te] += pred
                        metrics.append(dict(zip(run_cols, run)) | stats | hashes | dict(
                            n_training_pool=len(pool), n_train=len(tr), n_test=len(te), n_total=len(df),
                            availability_realized=len(tr) / len(df),
                            training_pool_fraction_realized=len(tr) / len(pool),
                            n_inner_folds=len(folds), estimator_seed=rs, inner_split_hash=signature,
                            candidate_count=len(cfg["candidates"][f]),
                            source_family=cfg.get("source_families", {}).get(t, "")))
                        for s in scores:
                            it, iv = folds[s["inner_fold"]]
                            params = cfg["candidates"][f][s["candidate_id"]]
                            inner.writerow((*run, *(s[k] for k in scores_cols), len(it), len(iv),
                                            json.dumps(params, sort_keys=True)))
                        source = arrays["__source_" + t] if variant == "HTL" else None
                        held.writerows((*run, ids[i], studies[i], arrays[t][i], p,
                                        source[i] if source is not None else "") for i, p in zip(te, pred))
                    progress += 1
                    if monotonic() - last >= 20 or progress == total:
                        print(f"SFRC pairs {progress}/{total} | {mode}, {a:.0%}, repeat {rep + 1}",
                              flush=True)
                        last = monotonic()
            # A specimen can remain untested, especially with only a few repeats.
            tested = np.flatnonzero(counts)
            for key, values in sums.items():
                actual = arrays[key[0]]
                values[tested] /= counts[tested]
                average.writerows((mode, a, *key, ids[i], studies[i], actual[i], values[i],
                                   values[i] - actual[i], counts[i], len(df)) for i in tested)
    frame = pd.DataFrame(metrics)
    frame.to_csv(tables / "metrics_by_split.csv", mode="x", index=False)
    if cfg.get("zenodo_record"):
        # The original analysis read each CSV shard once before concatenating
        # the scores. Retain the original numerical output alongside this view.
        published = pd.read_csv(tables / "metrics_by_split.csv")
        published.to_csv(tables / "metrics_by_split_archival.csv", mode="x", index=False)
    _summary(frame).to_csv(tables / "metrics_mean_SD.csv", mode="x", index=False)
