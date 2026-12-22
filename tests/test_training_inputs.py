"""Synthetic CSV and fold checks. No model fitting or study data required."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from sfrc_training.inputs import read_beams, rc_folds


class BeamCSVTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name) / "beams.csv"
        self.folds = Path(tmp.name) / "folds.csv"
        self.base = dict(b_mm=200, d_mm=250, a_over_d=3, fc_MPa=40, rho_pct=2)
        self.rc = [dict(self.base, Record_ID=f"{i:03d}", Study_Key=f"{i // 2:02d}", Vu_kN=70 + i)
                   for i in range(15)]

    def load(self, rows, domain="RC"):
        pd.DataFrame(rows).to_csv(self.raw, index=False, encoding="utf-8-sig")
        return read_beams(self.raw, domain)

    def test_derived_targets_and_ids(self):
        beams = self.load([dict(self.base, Vu_kN=100), dict(self.base, tau_u_MPa=1.2)])
        np.testing.assert_allclose(beams.Vu_kN, [100, 60])
        np.testing.assert_allclose(beams.tau_u_MPa, [2, 1.2])
        self.assertEqual(list(beams.Record_ID), ["RC-0001", "RC-0002"])
        self.assertNotIn("Study_Key", beams)

    def test_rc_rounds_only_derived_stress_to_12_significant_digits(self):
        # 7, 70 and 700 kN give three different orders of magnitude in MPa.
        base = dict(self.base, d_mm=300)
        supplied = 1.1666666666661
        rows = [dict(base, Vu_kN=v) for v in (7, 70, 700)]
        rows.append(dict(base, Vu_kN=70, tau_u_MPa=supplied))
        beams = self.load(rows)
        self.assertEqual(list(beams.tau_u_MPa),
                         [0.116666666667, 1.16666666667, 11.6666666667, supplied])
        self.assertEqual(list(beams.Vu_kN), [7, 70, 700, 70])
        sfrc = self.load([dict(base, Vu_kN=70, Vf_pct=1, AR=60)], "SFRC")
        self.assertEqual(sfrc.tau_u_MPa.iloc[0], 1.16666666667)

    def test_rc_workbook_and_csv_export_agree(self):
        from openpyxl import Workbook

        path = self.raw.with_suffix(".xlsx")
        book = Workbook()
        sheet = book.create_sheet("Data")
        sheet.append(["Record_ID", "Reference_ID", "b_mm", "d_mm", "a_over_d",
                      "fc_prime_MPa", "rho_pct", "Vu_kN"])
        sheet.append(["009", "A", 200, 300, 3, 42.7, 2, 70])
        sheet.append(["004", "B", 200, 300, 3, 42.7, 2, 7])
        book.save(path)
        pd.DataFrame(list(sheet.values)[1:], columns=list(sheet.values)[0]).to_csv(self.raw, index=False)
        beams = read_beams(path, "RC")
        pd.testing.assert_frame_equal(beams, read_beams(self.raw, "RC"))
        self.assertEqual(list(beams.Record_ID), ["009", "004"])
        self.assertEqual(list(beams.Study_Key), ["A", "B"])
        self.assertEqual(list(beams.fc_MPa), [42.7, 42.7])
        self.assertEqual(list(beams.tau_u_MPa), [1.16666666667, 0.116666666667])
        sheet.title = "Other"
        book.save(path)
        with self.assertRaisesRegex(ValueError, "Data"):
            read_beams(path, "RC")

    def test_rc_rejects_duplicate_strength_columns(self):
        with self.assertRaisesRegex(ValueError, "unique"):
            self.load([dict(self.rc[0], fc_prime_MPa=44)])

    def test_supplied_measurements_kept_and_discrepancy_warned(self):
        with self.assertWarnsRegex(UserWarning, "units"):
            beams = self.load([dict(self.base, Vu_kN=100, tau_u_MPa=3.5)])
        self.assertEqual(beams.iloc[0].tau_u_MPa, 3.5)
        self.assertEqual(beams.iloc[0].Vu_kN, 100)

    def test_sfrc_features_are_derived_from_raw_columns(self):
        common = dict(self.base, Vu_kN=75, Vf_pct=1, RI=99, __source_Vu_kN=250,
                      source_pred=150, Reference_ID="ignore", predicted=123)
        beams = self.load([dict(common, Lf_mm=30, Df_mm=.5, fsp_MPa=3.2),
                           dict(common, AR=50, fr_MPa=6.4)], "SFRC")
        self.assertFalse({"source_pred", "predicted", "__source_Vu_kN", "Reference_ID"} & set(beams))
        np.testing.assert_allclose(beams.AR, [60, 50])
        np.testing.assert_allclose(beams.RI, [.6, .5])
        self.assertEqual(list(beams.fsp_observed), [True, False])
        self.assertEqual(list(beams.fr_observed), [False, True])
        self.assertEqual(beams.fsp_MPa[0], 3.2)
        self.assertEqual(beams.fr_MPa[1], 6.4)
        self.assertTrue((beams[["fr_MPa", "fsp_MPa"]] > 0).all().all())

    def test_prepared_table_preserves_observation_flags(self):
        row = dict(self.base, AR=60, Vf_pct=1, Vu_kN=75, fsp_MPa=99, fr_MPa=6.2,
                   fsp_observed=False, fr_observed=True, fsp_MPa_observed=0)
        d = self.load([row], "SFRC")
        self.assertFalse(d.fsp_observed.iloc[0])
        self.assertTrue(d.fr_observed.iloc[0])
        self.assertNotEqual(d.fsp_MPa.iloc[0], 99)
        self.assertEqual(d.fr_MPa.iloc[0], 6.2)
        for extra in (dict(fsp_MPa_observed=1), dict(fr_MPa=""), dict(fr_observed="unknown")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.load([row | extra], "SFRC")

    def test_rc_table_excludes_fiber_specimens(self):
        with self.assertRaisesRegex(ValueError, "Vf_pct"):
            self.load([dict(self.rc[0], Vf_pct=1)])
        self.assertEqual(len(self.load([dict(self.rc[0], Vf_pct=0)])), 1)

    def test_invalid_measurements(self):
        for key, value in (("d_mm", 0), ("fc_MPa", "x"), ("Vu_kN", ""),
                           ("Vu_kN", "inf"), ("tau_u_MPa", -1), ("tau_u_MPa", "missing")):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                self.load([self.rc[0] | {key: value}])
        for extra in ({}, {"Df_mm": 0, "Lf_mm": 10}, {"AR": 0}, {"AR": 50, "a_over_d": 1.7}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.load([dict(self.base, Vf_pct=1, Vu_kN=75) | extra], "SFRC")

    def test_bad_headers_and_encoding(self):
        for blob, term in ((b"a, a\n1,2\n", "header"), (b"a,b\n1,2,3\n", "fields"),
                           (b"a;b\n1;2\n", "comma"), (b"\xff\xfe", "UTF-8")):
            self.raw.write_bytes(blob)
            with self.subTest(blob=blob), self.assertRaisesRegex(ValueError, term):
                read_beams(self.raw, "RC")

    def test_identifiers_and_domain(self):
        beams = self.load([dict(self.rc[0], Record_ID=" 001 ", Study_Key=" NA ")])
        self.assertEqual((beams.Record_ID[0], beams.Study_Key[0]), ("001", "NA"))
        for extra in (dict(Record_ID="000"), dict(Record_ID=" "), dict(Study_Key=""), dict(domain="SFRC")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.load([self.rc[0], self.rc[1] | extra])

    def test_generated_and_provided_folds(self):
        df = self.load(self.rc)
        ledger = rc_folds(df, None, 42)
        pd.testing.assert_frame_equal(ledger, rc_folds(df, None, 42))
        self.assertEqual(set(ledger.fold), set(range(5)))
        self.assertFalse(ledger.fold.equals(rc_folds(df, None, 43).fold))
        ledger.iloc[::-1].to_csv(self.folds, index=False)
        pd.testing.assert_frame_equal(ledger, rc_folds(df, self.folds, 43))

    def test_invalid_fold_schedules(self):
        df = self.load(self.rc)
        ledger = rc_folds(df)
        for name, value in (("fold", -1), ("fold", 1.5), ("Record_ID", "001"),
                            ("Record_ID", "xyz"), ("Study_Key", "misaligned")):
            invalid = ledger.astype(object)
            invalid.loc[0, name] = value
            invalid.to_csv(self.folds, index=False)
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                rc_folds(df, self.folds)
        with self.assertRaisesRegex(ValueError, "10 rows"):
            rc_folds(df.head(9))
        with self.assertRaisesRegex(ValueError, "distinct"):
            rc_folds(df.assign(Vu_kN=100))


if __name__ == "__main__":
    unittest.main()
