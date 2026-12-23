"""Independent benchmarks for full-availability Group 2 random-split results.

The values below are transcriptions of Tables S26, S27 and S29 of the
supplement. These checks are applied only after all predictions are fitted.
"""
import numpy as np

# Split order 0-24. Fixed tensile equations. TO RMSE, HTL RMSE, HTL minus TO.
S29 = [
    (39.18, 46.76, 7.58), (41.75, 42.04, 0.29), (74.13, 49.13, -25.00),
    (54.00, 36.41, -17.59), (53.36, 44.11, -9.24), (33.92, 39.97, 6.05),
    (44.12, 29.32, -14.80), (69.03, 109.29, 40.27), (40.92, 46.23, 5.31),
    (41.47, 36.70, -4.76), (54.24, 48.57, -5.68), (41.62, 53.46, 11.84),
    (36.08, 35.41, -0.67), (42.01, 42.87, 0.87), (61.63, 47.22, -14.41),
    (82.68, 79.56, -3.12), (60.48, 59.33, -1.15), (72.35, 50.92, -21.44),
    (47.30, 44.21, -3.08), (32.36, 37.47, 5.12), (49.39, 39.21, -10.18),
    (37.65, 45.50, 7.85), (38.17, 36.36, -1.81), (57.29, 47.52, -9.77),
    (43.55, 46.58, 3.04),
]

# n, TO RMSE, HTL RMSE, TO MAE, HTL MAE in the original stratum order.
S26 = [
    (131, 29.55, 25.56, 18.62, 17.81), (67, 45.60, 51.11, 33.82, 36.83),
    (17, 87.69, 67.70, 54.89, 46.63), (12, 65.61, 65.88, 54.34, 57.13),
    (109, 38.38, 32.60, 24.99, 22.86), (71, 37.71, 37.03, 24.28, 24.93),
    (18, 85.81, 79.89, 53.77, 59.99), (29, 38.09, 46.42, 30.13, 32.32),
    (18, 24.29, 24.31, 20.23, 18.34), (51, 37.08, 37.27, 27.87, 27.80),
    (64, 58.94, 46.75, 33.55, 28.89), (74, 41.28, 46.39, 27.61, 31.16),
    (20, 18.64, 22.35, 15.69, 18.82), (227, 43.83, 41.48, 27.71, 27.66),
]

# Capacity <400 and >=400 kN, TO then HTL. n, RMSE, MAE, signed error, MAPE.
S27 = [
    (205, 30.74, 21.99, 4.42, 14.71), (205, 30.89, 22.18, 1.57, 14.94),
    (22, 104.97, 80.94, -70.59, 13.42), (22, 94.15, 78.69, -37.72, 13.82),
]


def rmse(e):
    return np.sqrt(np.mean(e * e))


def check(label, result, reference):
    if tuple(round(float(x), 2) for x in result) != tuple(reference):
        raise AssertionError(f"{label}: got {result}, expected {reference}")


def verify(df, to, htl):
    """Reject a mismatch at any published precision before writing CSV files."""
    y = df.Vu_kN.to_numpy(float)
    if not (to.shape == htl.shape == (227, 25)
            and np.array_equal(np.isfinite(to), np.isfinite(htl))
            and np.all(np.isfinite(to).sum(axis=0) == 68)
            and np.all(np.isfinite(to).sum(axis=1) > 0)):
        raise AssertionError("The held-out prediction matrices do not match the design.")
    for i, reference in enumerate(S29):
        idx = np.isfinite(to[:, i])
        a, b = [rmse(p[idx, i] - y[idx]) for p in (to, htl)]
        check(f"S29 split {i}", (a, b, b - a), reference)
    errors = [np.nanmean(p, axis=1) - y for p in (to, htl)]
    i = 0
    for col, edges in (("d_mm", [300, 600, 900]), ("fc_MPa", [40, 60, 80]),
                       ("Vf_pct", [0.5, 0.75, 1.0, 1.5]), ("d_mm", [])):
        bins = np.digitize(df[col].to_numpy(), edges)
        for j in range(len(edges) + 1):
            a, b = [e[bins == j] for e in errors]
            check(f"S26 row {i+1}", (len(a), rmse(a), rmse(b),
                                     abs(a).mean(), abs(b).mean()), S26[i])
            i += 1
    i = 0
    for mask in (y < 400, y >= 400):
        for all_errors in errors:
            e = all_errors[mask]
            check(f"S27 row {i+1}", (len(e), rmse(e), abs(e).mean(), e.mean(),
                                     100 * abs(e / y[mask]).mean()), S27[i])
            i += 1
    print("Verified 25 fixed-equation rows of S29, all 14 rows of S26 and all 4 rows of S27.")
