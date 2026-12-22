"""Synthetic checks for Table 1, Fig. 13(b–f), R8/R20 and Section 2.2."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from manuscript_equations import ACI, SHARED, aci_screens, main, metrics, section22_distances, table1


def beams():
    return pd.DataFrame({
        "Record_ID": ["001", "002", "003"],
        "b_mm": [200, 250, 300], "d_mm": [250, 300, 440],
        "a_over_d": [2, 3.4, 4], "fc_MPa": [25, 40, 64],
        "rho_pct": [1.5, 2, 3], "Vf_pct": [0.75, 1, 1.5],
        "AR": [60, 80, 65], "Vu_kN": [100, 200, 300],
    })


class ManuscriptEquationTests(unittest.TestCase):
    def test_all_equations_against_scalar_stress_expressions(self):
        # Independent checks in MPa. Substitution for c eliminates beta1 in Vcc.
        # Test each beta1 regime, both a/d branches and the d = 300 mm boundary.
        data = beams()
        data["fsp_MPa"] = 99  # Table 1 uses its own fsp for every beam.
        actual = table1(data)
        expected_rows = []
        for area, fc, a_d, rho, vf, ar, beta, e, coeff in [
            (50, 25, 2, .015, .0075, 60, .85, 1.7, .251 + .173*.75 + .069*.75**2),
            (75, 40, 3.4, .02, .01, 80, 1.05 - 2/6.894757293, 1, .202 + .377 - .113),
            (132, 64, 4, .03, .015, 65, .65, 1, .202 + .377*1.5 - .113*2.25),
        ]:
            root = math.sqrt(fc)
            f = vf * ar
            split = 1.25 * fc / (20 - math.sqrt(f)) + .7 + math.sqrt(f)
            kwak = 3.7 * e * (split**2 * rho / a_d)**(1/3) + .8 * .41 * 4.15 * f
            steel = rho * 413.68544 / .85
            capped = min(rho, .02) * 413.68544 / .85
            singh = .11 * steel + .425 * root * f * (1 - steel/(beta*fc)) * math.sqrt(3)
            sigma = 2.757902917 * ar * .0075 * math.sqrt(vf/.0075)
            dinh = .11 * capped + sigma * (1 - capped/(beta*fc)) * math.tan(math.radians(50))
            expected_rows.append(np.array([.29*root, kwak, singh, coeff*root, dinh]) * area)
        order = [ACI, "Kwak_kN", "Singh_Jain_kN", "Sahoo_Sharma_kN", "Dinh_kN"]
        np.testing.assert_allclose(actual[order], expected_rows, rtol=1e-12)
        inferred = data.rename(columns={"AR": "Lf_mm"}).assign(Df_mm=1.0)
        pd.testing.assert_frame_equal(table1(inferred), actual)

    def test_pooled_statistics_use_observed_mean_and_sample_cov(self):
        row = metrics([10, 20], [10, 10])
        self.assertAlmostEqual(row["R2"], -1)
        self.assertAlmostEqual(row["RMSE_kN"], math.sqrt(50))
        self.assertEqual(row["MAE_kN"], 5)
        self.assertEqual(row["mean_test_over_pred"], 1.5)
        self.assertAlmostEqual(row["COV_pct"], 100/math.sqrt(2)/1.5)
        self.assertTrue(math.isnan(metrics([10], [9])["R2"]))
        self.assertTrue(math.isnan(metrics([10], [9])["COV_pct"]))
        self.assertEqual(metrics([], [])["n"], 0)
        with self.assertRaises(ValueError):
            metrics([10], [0])

    def test_aci_provisional_screen_boundaries(self):
        data = pd.DataFrame({
            "fc_MPa": [39, 39, 40, 41, 39, 39, 39, 42],
            "d_mm": [599, 500, 599, 609, 600, 610, 400, 400],
            "AR": [50, 100, 90, 42, 80, 75, 49, 66],
            "Vf_pct": [.75, .74, .75, .8, .8, .8, .75, 1],
        })
        masks, counts = aci_screens(data)
        for name, rows in [("A", [0, 1]), ("B", [0]), ("C", [0, 2, 3, 4, 6])]:
            np.testing.assert_array_equal(np.flatnonzero(masks[name]), rows)
        self.assertEqual(list(counts.values()), [5, 6, 4, 2, 2, "Unknown"])

    def test_reference_uses_all_rc_for_scale_and_distinct_points_for_neighbors(self):
        # Each RC column has sample SD sqrt(2). The distinct RC points share
        # one coordinate axis with gaps 1 and 2 in each of five dimensions.
        def points(values):
            return pd.DataFrame({key: np.array(values) + 3 for key in SHARED})
        x, y = points([0, 0, 1, 3]), points([1, 1.5, 6])
        distances, summary = section22_distances(x, y)
        unit = math.sqrt(5/2)
        np.testing.assert_allclose(distances, [0, .5*unit, 3*unit], atol=1e-14)
        self.assertAlmostEqual(summary["RC_NN_p95"], 1.9*unit)
        self.assertEqual(summary["n_distinct_RC"], 3)
        self.assertEqual(summary["n_SFRC_above_RC_p95"], 1)
        with self.assertRaises(ValueError):
            section22_distances(x.assign(b_mm=100), y)

    def test_cli_keeps_ids_converts_stress_and_protects_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            out = base / "results"
            data = beams()
            stress = data.Vu_kN * 1000 / (data.b_mm * data.d_mm)
            data.drop(columns="Vu_kN").assign(tau_u_MPa=stress).to_csv(base / "sf.csv", index=False)
            data[SHARED].to_csv(base / "rc.csv", index=False)
            args = ["--sfrc", str(base / "sf.csv"), "--out", str(out)]
            main(args + ["--rc", str(base / "rc.csv")])
            self.assertEqual(len(list(out.glob("*.csv"))), 5)
            report = pd.read_csv(out / "table1_predictions.csv", dtype={"Record_ID": str})
            self.assertEqual(report.Record_ID.tolist(), data.Record_ID.tolist())
            np.testing.assert_allclose(report.Vu_kN, data.Vu_kN)
            np.testing.assert_allclose(report.nearest_RC_distance, 0)
            self.assertEqual(pd.read_csv(out / "figure13_equation_metrics.csv").n.tolist(), [3]*5)
            existing = (out / "table1_predictions.csv").read_bytes()
            with self.assertRaises(FileExistsError):
                main(args)
            self.assertEqual((out / "table1_predictions.csv").read_bytes(), existing)


if __name__ == "__main__":
    unittest.main()
