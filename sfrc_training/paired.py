"""Matched comparisons of the metrics from the SFRC outer test sets.

Every difference uses HTL minus TO. Each repeat contributes one observation,
including exact ties. Overlap between test sets makes the corrected interval
approximate and the unadjusted signed-rank test exploratory.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GROUP = ["split_mode", "availability", "group", "family", "target"]
METRICS = ["R2", "RMSE", "MAE"]
SIZES = ["n_train", "n_test"]
IDENTITY = ["train_hash", "test_hash", "pool_hash", "inner_split_hash",
            "estimator_seed", "n_inner_folds"]


def _align(frame):
    """Reject missing or duplicate matches instead of silently dropping trials."""
    keys = GROUP + ["repeat"]
    required = keys + ["variant"] + SIZES + METRICS
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in metrics_by_split.csv: {sorted(missing)}")
    identity = [name for name in IDENTITY if name in frame]
    if frame.empty or frame[required + identity].isna().any().any():
        raise ValueError("Incomplete split metrics or missing pair identifiers.")
    if set(frame.variant) != {"TO", "HTL"}:
        raise ValueError("Expected TO and HTL rows only.")
    for name in ["availability", "repeat"] + SIZES + METRICS:
        frame[name] = pd.to_numeric(frame[name], errors="raise")
        if pd.api.types.is_bool_dtype(frame[name]) or not np.isfinite(frame[name]).all():
            raise ValueError(f"Invalid or nonfinite {name} in split metrics.")
        if name in METRICS:
            frame[name] = frame[name].astype(float)
    if not frame.availability.between(0, 1, inclusive="right").all():
        raise ValueError("Availability must be a fraction in (0, 1].")
    for name in ["repeat"] + SIZES:
        minimum = 0 if name == "repeat" else 1
        if (frame[name] % 1 != 0).any() or (frame[name] < minimum).any():
            raise ValueError(f"Invalid {name} in split metrics.")
    if (frame[["RMSE", "MAE"]] < 0).any().any():
        raise ValueError("Negative absolute or root mean squared error.")
    if frame.duplicated(keys + ["variant"]).any():
        raise ValueError("Duplicate variant in a paired split.")
    to, htl = [frame.loc[frame.variant == v].set_index(keys).sort_index()
               for v in ("TO", "HTL")]
    if not to.index.equals(htl.index):
        raise ValueError("Each configuration and repeat must have both TO and HTL.")
    # Repeats in an evaluation run start at zero and share a common count.
    expected = int(frame["repeat"].max()) + 1
    if (to.groupby(level=GROUP).size() != expected).any():
        raise ValueError("Missing repeat in the matched evaluation schedule.")
    for name in SIZES + identity:
        if not to[name].equals(htl[name]):
            raise ValueError(f"Mismatched {name} between paired TO and HTL rows.")
    return to, htl


def _statistics(delta, metric, ratio):
    n = len(delta)
    mean = float(np.mean(delta))
    sd = float(np.std(delta, ddof=1)) if n > 1 else np.nan
    se = sd * np.sqrt(1 / n + ratio)
    half = stats.t.ppf(0.975, n - 1) * se if n > 1 else np.nan
    if not np.isfinite(mean) or (n > 1 and not np.isfinite([sd, se, half]).all()):
        raise ValueError(f"Nonfinite paired summary for {metric}. Check units and scales.")
    # Use the recorded differences at full precision. Remove zeros only for Wilcoxon.
    nz = delta[delta != 0]
    wins = int(np.sum(nz > 0 if metric == "R2" else nz < 0))
    statistic = pvalue = np.nan
    if n == 1:
        status = "single_repeat"
    elif len(nz) == 0:
        status = "all_ties"
    else:
        status = "exploratory"
        statistic, pvalue = stats.wilcoxon(nz, alternative="two-sided",
                                           correction=False, method="auto")
    # With no observed spread, leave the t test undefined for a constant
    # nonzero difference. An all-zero contrast is assigned p = 1.
    resampling = np.nan
    if n > 1:
        if se > 0:
            resampling = 2 * stats.t.sf(abs(mean) / se, n - 1)
        elif not len(nz):
            resampling = 1.0
    return {
        "metric": metric, "difference_definition": "HTL minus TO", "n_pairs": n,
        "htl_wins": wins, "ties": n - len(nz), "htl_losses": len(nz) - wins,
        "delta_mean": mean, "delta_sd": sd, "mean_test_train_ratio": ratio,
        "improvement_mean": mean if metric == "R2" else -mean,
        "p_resampling_unadjusted": resampling,
        "corrected_se": se, "corrected_ci_low": mean - half,
        "corrected_ci_high": mean + half, "n_nonzero": len(nz),
        "wilcoxon_statistic": statistic, "wilcoxon_p_unadjusted": pvalue,
        "inference_status": status,
    }


def summarize_pairs(out: Path) -> None:
    """Write one row per configuration and metric, with corrected 95% limits."""
    tables = Path(out) / "tables"
    frame = pd.read_csv(tables / "metrics_by_split.csv", float_precision="round_trip")
    to, htl = _align(frame)
    paired = htl[METRICS] - to[METRICS]
    paired["ratio"] = to.n_test / to.n_train
    rows = []
    for key, part in paired.groupby(level=GROUP):
        ratio = float(part.ratio.mean())
        for name in METRICS:
            values = part[name].to_numpy(dtype=float)
            rows.append({**dict(zip(GROUP, key)), **_statistics(values, name, ratio)})
    summary = pd.DataFrame(rows)
    summary["p_resampling_Holm"] = np.nan
    summary["holm_family_size"] = summary.groupby("metric")["metric"].transform("size")
    for _, group in summary.groupby("metric"):
        # Include every planned contrast in the family even if a test is undefined.
        ordered = group.p_resampling_unadjusted.dropna().sort_values()
        adjusted = ordered.to_numpy() * (len(group) - np.arange(len(ordered)))
        summary.loc[ordered.index, "p_resampling_Holm"] = np.minimum(1, np.maximum.accumulate(adjusted))
    summary.to_csv(tables / "paired_HTL_minus_TO.csv", index=False)
