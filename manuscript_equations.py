"""Recalculate the five reference equations in Table 1 and the Section 2.2 distances.

    python manuscript_equations.py --sfrc data/SFRC.csv --rc data/RC.csv --out new_results

Use the study's 227 SFRC rows for Fig. 13(b–f) and all 794 RC rows for the distance
reference. Smaller data sets are allowed for checking calculations. Every supplied
SFRC row is scored once. No model is fitted. Figure 13(a) uses separate ML results.
The response-letter screens R8 and R20 are provisional. They cannot establish
compliance with the design guide or substitute for post-cracking data.

Input units follow data/README.md. Table 1 uses mm, MPa, decimal fractions and kN.
Compressive strength is treated as cylinder strength. The calculations assume
hooked-end fibers, bond factor 1, fy = 413.68544 MPa, and no stirrup contribution
or additional resistance factor. The ACI lower bound is a design reference.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sfrc_training.inputs import _read


SHARED = ["b_mm", "d_mm", "a_over_d", "fc_MPa", "rho_pct"]
ACI = "ACI_544_4R_18_lower_bound_kN"


def _column(frame, name, *, optional=False):
    if name not in frame:
        if optional:
            return np.full(len(frame), np.nan)
        raise ValueError(f"Missing column {name}.")
    raw = frame[name].replace(r"^\s*$", np.nan, regex=True)
    values = pd.to_numeric(raw, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(values).any() or (not optional and np.isnan(values).any()):
        raise ValueError(f"{name} contains missing or nonfinite values.")
    return values


def _shared(frame):
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError("Use a nonempty table with unique column names.")
    x = np.column_stack([_column(frame, name) for name in SHARED])
    if (x[:, :4] <= 0).any() or (x[:, 4] < 0).any() or (x[:, 4] > 100).any():
        raise ValueError("Check positive geometry, strength and rho_pct in [0, 100].")
    return x


def _fibers(frame):
    volume = _column(frame, "Vf_pct")
    ar = _column(frame, "AR", optional=True)
    missing = np.isnan(ar)
    if missing.any():
        part = frame.loc[missing]
        length, diameter = _column(part, "Lf_mm"), _column(part, "Df_mm")
        if (length <= 0).any() or (diameter <= 0).any():
            raise ValueError("Fiber lengths and diameters must be positive.")
        ar = ar.copy()
        ar[missing] = length / diameter
    if (volume < 0).any() or (volume > 100).any() or (ar <= 0).any():
        raise ValueError("Check Vf_pct in [0, 100] and positive AR.")
    return volume, ar


def table1(frame):
    """Return five predictions in kN, preserving row order and the input index."""
    b, d, a_over_d, fc, rho_pct = _shared(frame).T
    u, ar = _fibers(frame)
    rho, vf = rho_pct / 100, u / 100
    area = b * d / 1000  # MPa times this factor gives kN
    root_fc = np.sqrt(fc)
    fy = 413.68544
    beta1 = np.clip(1.05 - 0.05 * fc / 6.894757293, 0.65, 0.85)

    # Kwak uses an internal estimate, independent of any measured Group 2 fsp.
    factor = vf * ar
    if (factor >= 400).any():
        raise ValueError("Kwak requires 20 - sqrt(Vf * AR) > 0. Check fiber units.")
    fcu = fc / 0.8
    fsp = fcu / (20 - np.sqrt(factor)) + 0.7 + np.sqrt(factor)
    e = np.maximum(1, 3.4 / a_over_d)
    vb = 0.41 * 4.15 * factor
    kwak = area * (3.7 * e * fsp ** (2 / 3) * np.cbrt(rho / a_over_d) + 0.8 * vb)

    def compression_and_fibers(ratio, sigma, angle):
        c = ratio * d * fy / (0.85 * beta1 * fc)
        vcc = 0.11 * fc * beta1 * c * b / 1000
        return vcc + sigma * b * (d - c) / np.tan(np.deg2rad(angle)) / 1000

    singh = compression_and_fibers(rho, 0.425 * root_fc * factor, 30)
    dinh_stress = 2.757902917 * ar * np.sqrt(0.0075 * vf)
    dinh = compression_and_fibers(np.minimum(rho, 0.02), dinh_stress, 40)
    # Sahoo and Sharma use volume in percent and the second branch at 300 mm.
    coefficient = np.where(d < 300, 0.251 + 0.173 * u + 0.069 * u**2,
                           0.202 + 0.377 * u - 0.113 * u**2)
    return pd.DataFrame({
        ACI: 0.29 * root_fc * area,
        "Kwak_kN": kwak,
        "Singh_Jain_kN": singh,
        "Sahoo_Sharma_kN": coefficient * root_fc * area,
        "Dinh_kN": dinh,
    }, index=frame.index)


def metrics(observed, predicted):
    """Appendix A and Section 5.2. Blank R² for constant observations, blank
    sample COV with fewer than two observations. Empty subsets retain n = 0.
    """
    y, p = np.asarray(observed, float), np.asarray(predicted, float)
    if y.ndim != 1 or y.shape != p.shape:
        raise ValueError("Observed and predicted capacities must be paired vectors.")
    if not (np.isfinite(y).all() and np.isfinite(p).all()) or (y <= 0).any() or (p <= 0).any():
        raise ValueError("Measured-to-predicted ratios need finite, positive capacities.")
    n = len(y)
    residual = y - p
    sst = np.sum((y - y.mean())**2) if n else 0
    ratio = y / p
    return {
        "n": n,
        "R2": 1 - np.sum(residual**2) / sst if n and np.ptp(y) > 0 else np.nan,
        "RMSE_kN": np.sqrt(np.mean(residual**2)) if n else np.nan,
        "MAE_kN": np.mean(np.abs(residual)) if n else np.nan,
        "mean_test_over_pred": ratio.mean() if n else np.nan,
        "COV_pct": 100 * ratio.std(ddof=1) / ratio.mean() if n > 1 else np.nan,
    }


def aci_screens(frame):
    """R8 masks and R20 counts. Effective depth can exclude, never verify height."""
    fc, d = _column(frame, "fc_MPa"), _column(frame, "d_mm")
    volume, ar = _fibers(frame)
    strength, aspect = fc < 40, (ar >= 50) & (ar <= 100)
    both = strength & aspect
    subset_a = both & (d < 600)
    masks = {
        "All": np.ones(len(frame), dtype=bool),
        "A": subset_a,
        "B": subset_a & (volume >= 0.75),
        "C": (fc <= 41) & (d < 610) & (volume >= 0.75),
    }
    counts = {
        "fc_MPa < 40": strength.sum(),
        "50 <= AR <= 100": aspect.sum(),
        "Both criteria": both.sum(),
        "Both and d_mm >= 600": (both & (d >= 600)).sum(),
        "Both and d_mm < 600": subset_a.sum(),
        "Equivalent flexural strength ratio >= 75%": "Unknown",
    }
    return masks, counts


def section22_distances(rc, sfrc):
    """Standardize using all RC rows. Only the RC reference excludes duplicates.
    Exact equality of the five inputs defines distinct vectors, without rounding fc.
    Returns one SFRC distance per row plus a dictionary of summary statistics.
    """
    x, y = _shared(rc), _shared(sfrc)
    if len(x) < 2 or (np.ptp(x, axis=0) == 0).any():
        raise ValueError("All five RC variables must vary to define sample SDs.")
    mean, sd = x.mean(axis=0), x.std(axis=0, ddof=1)
    reference = (np.unique(x, axis=0) - mean) / sd
    target = (y - mean) / sd

    def nearest(points, exclude_self=False):
        # Computing one row at a time avoids a large pairwise distance matrix.
        result = np.empty(len(points))
        for i, point in enumerate(points):
            distances = np.linalg.norm(reference - point, axis=1)
            if exclude_self:
                distances[i] = np.inf
            result[i] = distances.min()
        return result

    threshold = np.percentile(nearest(reference, exclude_self=True), 95, method="linear")
    distances = nearest(target)
    return distances, {
        "n_RC": len(x), "n_distinct_RC": len(reference), "RC_NN_p95": threshold,
        "n_SFRC": len(y), "SFRC_NN_median": np.median(distances),
        "SFRC_NN_max": distances.max(), "n_SFRC_above_RC_p95": (distances > threshold).sum(),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sfrc", type=Path, required=True, help="SFRC.csv with Vu_kN or tau_u_MPa")
    parser.add_argument("--rc", type=Path, help="Optional RC.csv for the nearest-neighbor analysis")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)
    frame = _read(args.sfrc)
    preds = table1(frame)
    y = _column(frame, "Vu_kN", optional=True)
    missing = np.isnan(y)
    if missing.any():
        part = frame.loc[missing]
        y = y.copy()
        y[missing] = (_column(part, "tau_u_MPa") * _column(part, "b_mm")
                      * _column(part, "d_mm") / 1000)
    per_beam = preds.copy()
    per_beam.insert(0, "Vu_kN", y)
    ids = frame["Record_ID"] if "Record_ID" in frame else [f"SFRC-{i+1:04d}" for i in range(len(frame))]
    per_beam.insert(0, "Record_ID", ids)
    summary = [{"equation": key, **metrics(y, values)} for key, values in preds.items()]
    masks, counts = aci_screens(frame)
    r8 = []
    for key, mask in masks.items():
        r8.append({"provisional_subset": key, **metrics(y[mask], preds.loc[mask, ACI])})
        if key != "All":
            per_beam[f"R8_subset_{key}"] = mask
    outputs = {
        "table1_predictions.csv": per_beam,
        "figure13_equation_metrics.csv": pd.DataFrame(summary),
        "response_R8_aci.csv": pd.DataFrame(r8),
        "response_R20_aci.csv": pd.DataFrame(counts.items(), columns=["criterion", "n"]),
    }
    if args.rc:
        distances, stats = section22_distances(_read(args.rc), frame)
        per_beam["nearest_RC_distance"] = distances
        per_beam["above_RC_p95"] = distances > stats["RC_NN_p95"]
        outputs["section22_distances.csv"] = pd.DataFrame([stats])
    args.out.mkdir(parents=True, exist_ok=False)
    for name, table in outputs.items():
        table.to_csv(args.out / name, index=False, mode="x")
    print(f"Scored {len(frame)} SFRC rows. Wrote {len(outputs)} tables to {args.out}.")


if __name__ == "__main__":
    main()
