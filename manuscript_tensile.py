"""Appendix B and response Table R4. Diagnostic only, with no model refitting.

Run python manuscript_tensile.py --results RUN --out NEW_DIR after evaluation.
Table B1 / R4a uses all measurements. R4b ranks the three equations for each
property using only measurements in each outer training subset. An exact tie
at the minimum counts as joint first place for each tied equation. A subset
with no measurements is omitted only from that property's denominator and
the joint denominator. No shear response or test error enters the ranking.
This diagnostic does not evaluate the effect of reselecting the equations
on predictions of shear resistance.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

FIXED = {"fsp": "TR_SPLIT", "fr": "TADEPALLI"}
KEY = ["split_mode", "repeat", "availability"]


def candidates(beams):
    """Table B1, strengths in MPa. Vf_pct = 0.75 for a volume fraction of 0.75%."""
    fc, vf, ar = (beams[k].to_numpy(float) for k in ("fc_MPa", "Vf_pct", "AR"))
    if (not np.isfinite([fc, vf, ar]).all() or (fc <= 0).any() or (ar <= 0).any()
            or (vf < 0).any() or (vf > 100).any()):
        raise ValueError("Invalid compressive strength, fiber percentage or aspect ratio.")
    ri = vf / 100 * ar
    if "RI" in beams and not np.allclose(ri, beams.RI.to_numpy(float), rtol=1e-8, atol=1e-10):
        raise ValueError("RI must equal Vf_pct × AR / 100.")
    cube = (fc - 1.02 * ri) / (0.84 + 0.046 * ri)
    matrix = fc - 15.12 * vf + 4.71 * vf**2
    # Invalid roots on rows with no measurement of that property do not enter rankings.
    with np.errstate(invalid="ignore"):
        return {
            "fsp": {
                "TR_SPLIT": (0.63 + 0.288 * ri) * np.sqrt(cube) + 0.052 * ri,
                "MUSMAR": (0.6 + 0.4 * ri) * np.sqrt(fc),
                "SONG_HWANG_ADAPTED": 0.63 * np.sqrt(matrix) + 3.01 * vf - 0.02 * vf**2,
            },
            "fr": {
                "TADEPALLI": 0.625 * (1 + ri) * np.sqrt(fc),
                "MODIFIED_ADDITIVE": 0.79 * np.sqrt(fc) + 4.419 * ri,
                "TR_FLEXURAL": (0.97 + 0.295 * ri) * np.sqrt(cube) + 1.117 * ri,
            },
        }


def diagnostics(beams, assignments):
    ids = pd.Index(beams.Record_ID)
    if beams.empty or not ids.is_unique or ids.isna().any() or (ids.str.strip() == "").any():
        raise ValueError("Missing or duplicate frozen Record_ID.")
    all_rows, checks, scores = [], [], {}
    for prop, eqs in candidates(beams).items():
        flags = beams[prop + "_observed"].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False})
        if flags.isna().any():
            raise ValueError(f"Invalid {prop}_observed flag.")
        measured = flags.to_numpy(bool)
        y = beams[prop + "_MPa"].to_numpy(float)
        if not np.isfinite(y).all() or (y <= 0).any():
            raise ValueError(f"Expected completed positive {prop}_MPa values.")
        filled = y[~measured]
        fixed = eqs[FIXED[prop]][~measured]
        checks.append(dict(property=prop, fixed_equation=FIXED[prop], n_completed=len(filled),
                           n_mismatch=int((~np.isclose(fixed, filled, rtol=1e-8, atol=1e-10)).sum()),
                           max_abs_diff_MPa=np.max(abs(fixed-filled)) if len(filled) else np.nan))
        n = int(measured.sum())
        sst = np.sum((y[measured] - y[measured].mean())**2) if n else 0
        errors = np.column_stack(list(eqs.values())) - y[:, None]
        if not np.isfinite(errors[measured]).all():
            raise ValueError(f"Undefined Table B1 equation on a measured {prop} row.")
        for name, err in zip(eqs, errors[measured].T):
            all_rows.append(dict(property=prop, equation=name, fixed=name == FIXED[prop], n=n,
                                 R2=1-err.dot(err)/sst if sst else np.nan,
                                 RMSE_MPa=np.sqrt(np.mean(err**2)) if n else np.nan,
                                 MAE_MPa=np.mean(abs(err)) if n else np.nan))
        scores[prop] = measured, list(eqs), errors**2

    if assignments.empty or assignments.duplicated(KEY + ["Record_ID"]).any():
        raise ValueError("Empty assignments or repeated ID in one split.")
    if not assignments.outer_role.isin(["train", "test", "unused_training_pool"]).all():
        raise ValueError("Unknown outer_role.")
    if (not assignments.availability.between(0, 1, inclusive="right").all()
            or not assignments.split_mode.isin(["study", "random"]).all()
            or (assignments.repeat < 0).any() or (assignments.repeat % 1 != 0).any()):
        raise ValueError("Invalid split mode, repeat or availability.")
    details = []
    for key, part in assignments.groupby(KEY):
        pos = ids.get_indexer(part.Record_ID)
        train = pos[part.outer_role.eq("train").to_numpy()]
        if len(pos) != len(ids) or min(pos) < 0 or not len(train):
            raise ValueError(f"Incomplete or invalid assignments in {key}.")
        row = dict(zip(KEY, key), n_train=len(train))
        for prop, (mask, names, squared) in scores.items():
            chosen = train[mask[train]]
            rmse = np.sqrt(squared[chosen].mean(axis=0)) if len(chosen) else np.full(3, np.nan)
            winners = [name for name, value in zip(names, rmse) if value == rmse.min()]
            row[prop + "_n"] = len(chosen)
            row[prop + "_best"] = "|".join(winners)
            row[prop + "_fixed_best"] = FIXED[prop] in winners if winners else None
            for name, value in zip(names, rmse):
                row[name + "_RMSE_MPa"] = value
        details.append(row)

    detail = pd.DataFrame(details)
    frequencies = []
    for mode, data in detail.groupby("split_mode"):
        for label, frame in (("100%", data[data.availability == 1]), ("all_available", data)):
            if frame.empty:
                continue
            record = dict(split_mode=mode, scope=label, n_subsets=len(frame),
                          availabilities=",".join(f"{f:g}" for f in sorted(frame.availability.unique())))
            for name, props in (("fsp", ["fsp"]), ("fr", ["fr"]), ("both", ["fsp", "fr"])):
                flags = frame[[p + "_fixed_best" for p in props]].dropna()
                record[name + "_fixed_best"] = int(flags.all(axis=1).sum())
                record[name + "_eligible"] = len(flags)
            frequencies.append(record)
    return {"table_B1_R4a.csv": pd.DataFrame(all_rows), "table_R4b.csv": pd.DataFrame(frequencies),
            "tensile_rankings.csv": detail, "fixed_equation_check.csv": pd.DataFrame(checks)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(f"Choose a new output directory. {args.out} already exists.")
    columns = ["Record_ID", "fc_MPa", "Vf_pct", "AR", "RI", "fsp_MPa", "fr_MPa",
               "fsp_observed", "fr_observed"]
    beams = pd.read_csv(args.results / "input/frozen_model_inputs.csv", usecols=columns,
                        dtype=str, keep_default_na=False)
    assignments = pd.read_csv(args.results / "tables/outer_and_inner_assignments.csv.gz",
                              usecols=KEY + ["Record_ID", "outer_role"], keep_default_na=False,
                              dtype={"Record_ID": str, "repeat": int, "availability": float})
    outputs = diagnostics(beams, assignments)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, frame in outputs.items():
        frame.to_csv(args.out / name, index=False, mode="x")
    print("Diagnostic only. No shear models were refitted.")
    if outputs["fixed_equation_check.csv"].n_mismatch.sum():
        print("Warning: completed inputs differ from the fixed Appendix B equations.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as exc:
        raise SystemExit(str(exc)) from exc
