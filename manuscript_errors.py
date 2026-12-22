"""Recalculate S13, S26–S27, §5.3 and response R12–R13 from a completed evaluation.

python manuscript_errors.py --results RUN --out NEW_DIR

Use random holdouts including 100% availability and both response variables.
For the manuscript use every training fraction and the three target algorithms.
A shorter run reports only available fractions, splits and tested beams. R12–R13
restrict evaluation only. No model is refitted. All capacity errors are in kN.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ID = "Record_ID"
PAIR = ["repeat", ID]
VU = "Vu_kN"
TAU = "tau_u_MPa"
FAMILIES = ["XGB", "RF", "GBT"]
FEATURES = [VU, "b_mm", "d_mm", "fc_MPa", "Vf_pct", "a_over_d"]
METRICS = ["R2", "RMSE", "MAE"]


def score(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    error = pred - y
    sse = float(error @ error)
    sst = np.sum((y - y.mean())**2) if len(y) else 0.
    return dict(n=len(y), R2=1-sse/sst if sst > 0 else np.nan,
                RMSE=np.sqrt(sse/len(y)) if len(y) else np.nan,
                MAE=np.abs(error).mean() if len(y) else np.nan,
                mean_signed_error=error.mean() if len(y) else np.nan,
                MAPE_pct=100*np.abs(error/y).mean() if len(y) else np.nan,
                n_under=int((error < 0).sum()), SSE=sse)


def split_summary(frame, key):
    rows = []
    for name, group in frame.groupby(key, sort=False):
        row = {key: name, "n_splits": len(group), "n_nonempty": int((group.n > 0).sum())}
        for metric in METRICS:
            row[metric + "_mean"] = group[metric].mean()
            row[metric + "_SD"] = group[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def paired(frame, columns):
    if frame.empty or frame.duplicated(PAIR + ["variant"]).any():
        raise ValueError("Missing or duplicate prediction for a repeat and specimen.")
    p = frame.pivot(index=PAIR, columns="variant", values="predicted")
    if set(p.columns) != set(columns) or p.isna().any().any():
        raise ValueError("Unmatched held-out predictions.")
    return p[columns]


def route_results(direct, converted, beams):
    if not direct.index.equals(converted.index):
        raise ValueError("The direct and converted routes have different test specimens.")
    data = direct[["HTL"]].rename(columns={"HTL": "direct"}).join(beams, on=ID)
    data["converted"] = converted.HTL * data.b_mm * data.d_mm / 1000.
    rows = [dict(repeat=i, route=r, **score(part[VU], part[r]))
            for i, part in data.groupby(level="repeat") for r in ("direct", "converted")]
    by_split = pd.DataFrame(rows)
    means = data.groupby(level=ID).agg({VU: "first", "direct": "mean", "converted": "mean"})
    means["n_holdouts"] = data.groupby(level=ID).size()
    fig = pd.DataFrame([dict(route=r, **score(means[VU], means[r])) for r in ("direct", "converted")])
    return {"table_S13.csv": split_summary(by_split, "route"), "S13_by_split.csv": by_split,
            "fig8_by_beam.csv": means.reset_index(), "fig8_metrics.csv": fig}


def ranges(data):
    bins = {
        "d_mm": ([300, 600, 900], ["<300", "300 to <600", "600 to <900", "≥900"]),
        "fc_MPa": ([40, 60, 80], ["<40", "40 to <60", "60 to <80", "≥80"]),
        "Vf_pct": ([.50, .75, 1., 1.50], ["<0.50", "0.50 to <0.75", "0.75 to <1.00",
                                         "1.00 to <1.50", "≥1.50"]),
    }
    rows = []
    for name, (edges, labels) in bins.items():
        labels_used = pd.cut(data[name], [-np.inf, *edges, np.inf], right=False, labels=labels)
        for label in labels:
            part = data[labels_used == label]
            rows.append(dict(characteristic=name, interval=label, **pair_score(part)))
    rows.append(dict(characteristic="All", interval="Full range", **pair_score(data)))
    threshold = []
    for label, part in [("<400", data[data[VU] < 400]), ("≥400", data[data[VU] >= 400])]:
        for variant in ("TO", "HTL"):
            s = score(part[VU], part[variant])
            total = score(data[VU], data[variant])["SSE"]
            threshold.append(dict(interval=label, model=variant+"-XGB", **s,
                                  SSE_share_pct=100*s["SSE"]/total if total else np.nan))
    return {"table_S26.csv": pd.DataFrame(rows), "table_S27.csv": pd.DataFrame(threshold)}


def pair_score(frame):
    row = dict(n=len(frame))
    for v in ("TO", "HTL"):
        s = score(frame[VU], frame[v])
        row.update({v+"_"+k: s[k] for k in METRICS})
    return row


def diagnostics(beams, predictions):
    beams = beams.set_index(ID, verify_integrity=True)[FEATURES].astype(float)
    if (beams.empty or beams.index.isna().any() or (beams.index.str.strip() == "").any()
            or not np.isfinite(beams.to_numpy()).all() or (beams.drop(columns="Vf_pct") <= 0).any().any()
            or not beams.Vf_pct.between(0, 100).all()):
        raise ValueError("Invalid dimensions, material properties, capacity or specimen IDs.")
    random = predictions[(predictions.split_mode == "random") & predictions.family.isin(FAMILIES)]
    direct = random[random.target == VU]
    if (direct.empty or not direct.availability.between(0, 1, inclusive="right").all()
            or not direct[ID].isin(beams.index).all() or not np.isfinite(random.predicted).all()
            or not np.allclose(direct.actual, beams.loc[direct[ID], VU], atol=1e-8, rtol=1e-8)):
        raise ValueError("Invalid random holdouts or measured capacity inconsistent with frozen inputs.")
    full = random[(random.availability == 1) & (random.group == "Group2") & (random.family == "XGB")]
    anchor = paired(full[full.target == VU], ["TO", "HTL"])
    nominal = paired(full[(full.target == TAU) & (full.variant == "HTL")], ["HTL"])
    outputs = route_results(anchor, nominal, beams)
    r12, detail, near = [], [], []
    keys = ["group", "family", "availability"]
    for (group, family, share), part in direct.groupby(keys):
        pair = paired(part, ["TO", "HTL"])
        if not pair.index.equals(anchor.index):
            raise ValueError("Different random test specimens between training sizes or models.")
        data = pair.groupby(level=ID).mean().join(beams)
        if family == "XGB" and share == 1:
            if group == "Group2":
                outputs.update(ranges(data))
            if group == "Group1":
                for i, test in pair.join(beams, on=ID).groupby(level="repeat"):
                    short = test[test.a_over_d.between(2., 2.5)]
                    for v in ("TO", "HTL"):
                        near.append(dict(repeat=i, variant=v, **score(short[VU], short[v])))
        at_two = data.a_over_d == 2.
        for label, sub in [("all", data), ("a/d = 2.0", data[at_two]), ("a/d != 2.0", data[~at_two])]:
            result = pair_score(sub)
            if family == "XGB" and share == 1:
                r12.append(dict(group=group, subset=label, **result))
            ok = np.isfinite(result["TO_R2"]) and np.isfinite(result["HTL_R2"])
            win = ok and result["HTL_R2"] > result["TO_R2"] and result["HTL_RMSE"] < result["TO_RMSE"]
            detail.append(dict(group=group, family=family, availability=share, subset=label,
                               **result, eligible=ok, HTL_win=win))
    if not near:
        raise ValueError("Group 1 XGB at full availability is required.")
    detail = pd.DataFrame(detail)
    if len(detail) != 3 * 2 * direct.family.nunique() * direct.availability.nunique():
        raise ValueError("Incomplete group, algorithm or availability grid.")
    both = pd.concat([detail, detail.assign(family="All")])
    summary = both.groupby(["group", "family", "subset"], sort=False).agg(
        HTL_wins=("HTL_win", "sum"), eligible=("eligible", "sum"), n_comparisons=("eligible", "size"))
    near = pd.DataFrame(near)
    outputs.update({"table_R12.csv": pd.DataFrame(r12), "table_R13.csv": summary.reset_index(),
                    "R13_by_availability.csv": detail, "section_5_3_by_split.csv": near,
                    "section_5_3.csv": split_summary(near, "variant")})
    return outputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Choose a new directory. {args.out} already exists.")
    read = dict(dtype={ID: str}, keep_default_na=False)
    beams = pd.read_csv(args.results / "input/frozen_model_inputs.csv", usecols=[ID]+FEATURES, **read)
    cols = PAIR + ["split_mode", "group", "family", "availability", "variant", "target", "actual", "predicted"]
    pred = pd.read_csv(args.results / "tables/heldout_predictions.csv.gz", usecols=cols, **read)
    outputs = diagnostics(beams, pred)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, df in outputs.items():
        df.to_csv(args.out / name, index=False, mode="x")
    print(f"Random holdouts cover {len(outputs['fig8_by_beam.csv'])} of {len(beams)} specimens.")
    print("R12 and R13 restrict evaluation only. No shear model was refitted.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
