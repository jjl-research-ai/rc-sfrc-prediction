"""Recalculate random-holdout summaries for Tables S1–S12 and S14–S17.

python manuscript_intervals.py --results RUN --out NEW_DIR

Intervals describe the mean of the individual test-set metrics. The limits
are untruncated and approximate. They are not paired HTL minus TO intervals.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

KEY = ["group", "target", "family", "variant", "availability"]
METRICS = ["R2", "RMSE", "MAE"]
SIZES = ["n_train", "n_test"]
TABLES = {
    ("Group1", "Vu_kN"): {"RF": 1, "GBT": 2, "XGB": 3, "ET": 14},
    ("Group1", "tau_u_MPa"): {"RF": 4, "GBT": 5, "XGB": 6, "ET": 15},
    ("Group2", "Vu_kN"): {"RF": 7, "GBT": 8, "XGB": 9, "ET": 16},
    ("Group2", "tau_u_MPa"): {"RF": 10, "GBT": 11, "XGB": 12, "ET": 17},
}
OUTPUT = "supplement_random_intervals.csv"


def summarize(frame):
    data = frame.loc[frame.split_mode == "random", KEY + ["repeat"] + SIZES + METRICS].copy()
    if data.empty or data.isna().any().any():
        raise ValueError("No complete random holdout data.")
    numeric = ["repeat", "availability"] + SIZES + METRICS
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(data[numeric].to_numpy()).all()
            or not data.availability.between(0, 1, inclusive="right").all()
            or not data.variant.isin(["TO", "HTL"]).all()
            or (data[SIZES] < 1).any().any() or (data["repeat"] < 0).any()
            or (data[SIZES + ["repeat"]] % 1 != 0).any().any()
            or (data[["MAE", "RMSE"]] < 0).any().any()):
        raise ValueError("Check the split identifiers, sizes and metric values.")
    if data.duplicated(KEY + ["repeat"]).any():
        raise ValueError("Duplicate repeat in a random holdout configuration.")
    repeats = set(data["repeat"])
    if repeats != set(range(len(repeats))):
        raise ValueError("Expected contiguous repeat indices starting at zero.")
    rows = []
    for key, part in data.groupby(KEY, sort=False):
        group, target, family, _, _ = key
        index = TABLES.get((group, target), {}).get(family)
        if not index:
            raise ValueError(f"Unknown group, target or family in {key}.")
        if set(part["repeat"]) != repeats or (part[SIZES].nunique() != 1).any():
            raise ValueError(f"Missing repeats or varying train/test sizes in {key}.")
        n, train, test = len(part), int(part.n_train.iloc[0]), int(part.n_test.iloc[0])
        scale = t.ppf(.975, n-1) * np.sqrt(1/n + test/train) if n > 1 else np.nan
        for metric in METRICS:
            mean, sd = part[metric].mean(), part[metric].std(ddof=1)
            rows.append(dict(table=f"S{index}", **dict(zip(KEY, key)), metric=metric,
                             n_train=train, n_test=test, n_splits=n, mean=mean, sample_SD=sd,
                             lower_95=mean-scale*sd, upper_95=mean+scale*sd))
    result = pd.DataFrame(rows)
    result["_index"] = result.table.str[1:].astype(int)
    return result.sort_values(["_index", "availability", "variant"], ascending=[True, True, False],
                              kind="stable").drop(columns="_index").reset_index(drop=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Choose a new output directory. {args.out} already exists.")
    frame = pd.read_csv(args.results / "tables/metrics_by_split.csv", float_precision="round_trip")
    result = summarize(frame)
    args.out.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.out / OUTPUT, index=False, mode="x")
    print(args.out / OUTPUT)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
