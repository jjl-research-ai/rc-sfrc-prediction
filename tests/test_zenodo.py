"""Small synthetic tests of the 12-digit export, CSV reader and study mode."""
import contextlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from openpyxl import Workbook

import train
from sfrc_training import zenodo
from sfrc_training.inputs import read_beams, read_frozen


class Reproduction(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_compute_response_before_rounding(self):
        path = self.root / "beams.csv"
        row = dict(b_mm=200.0000000032, d_mm=314.159265358979, a_over_d=3.5000000000000004,
                   Vu_kN=123.456789012345, AR=60, Vf_pct=1, rho_pct=1.5, fc_MPa=40,
                   fsp_MPa=4.12345678901234)
        pd.DataFrame([row, dict(row, tau_u_MPa=1.96487582301234)]).to_csv(path, index=False)
        result = read_beams(path, "SFRC")
        self.assertEqual(result.Vu_kN.tolist(), [123.456789012] * 2)
        self.assertEqual(result.a_over_d.tolist(), [3.5, 3.5])
        self.assertEqual(result.fsp_MPa.tolist(), [4.12345678901] * 2)
        self.assertEqual(result.tau_u_MPa.tolist(), [1.96487582293, 1.96487582301])

    def test_reloaded_features_and_text_ids(self):
        source = self.root / "source_selection"
        source.mkdir()
        (source / "selection_lock.json").write_text("{}")
        inp = pd.DataFrame({c: [20.] for c in train.BASE})
        inp["Record_ID"], inp["Study_Key"] = "001", "NA"
        inp["RI"] = 0.12345678901234568
        with patch.object(train, "source_model") as load:
            load.return_value = load, {}
            load.predict.return_value = np.array([5.0])
            used, _ = train.add_source_predictions(inp, self.root)
        path = self.root / "input/frozen_model_inputs.csv"
        self.assertEqual(used.RI[0], pd.read_csv(path).RI[0])
        self.assertNotEqual(used.RI[0], inp.RI[0])
        self.assertEqual((used.Record_ID[0], used.Study_Key[0]), ("001", "NA"))
        pd.testing.assert_frame_equal(used, read_frozen(path))

    def test_zenodo_mode_and_conflicts(self):
        args = train.parse_args(["--zenodo-dir", str(self.root)])
        cfg = train.settings(args)
        self.assertTrue(args.full_study and cfg["evaluation_requested"])
        self.assertEqual((cfg["repeats"], cfg["seed"]), (25, 20261017))
        self.assertEqual(len(cfg["availabilities"]) * len(cfg["split_modes"]), 20)
        self.assertIn("ET", cfg["families"])
        for extra in [["--seed", "77"], ["--evaluate"], ["--demo"], ["--deployment-cv", "random"]]:
            with self.subTest(extra=extra), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                train.parse_args(["--zenodo-dir", str(self.root), *extra])

    def test_workbook_order_and_distinct_study_labels(self):
        book = Workbook()
        ws = book.active
        ws.title = "Data"
        ws.append(["Record_ID", "Reference_ID", "Lf_over_Df_reported"])
        ledger = []
        for j in range(227):
            ws.append([f"{j:04d}", f"R{j % 27:02d}", 50])
            ledger.append(dict(Record_ID=f"{j:04d}", Study_Key=f"key{26 - j % 27:02d}"))
        book.save(self.root / zenodo.SFRC_FILE)
        path = self.root / zenodo.ROLES
        pd.DataFrame(ledger[::-1]).to_csv(path, index=False)
        data = zenodo.measurements(self.root)
        self.assertEqual(data.Record_ID.tolist(), [r["Record_ID"] for r in ledger])
        self.assertEqual((data.Study_Key[0], data.Reference_ID[0], data.AR[0]), ("key26", "R00", "50"))
        ledger[0]["Study_Key"] = "key25"
        pd.DataFrame(ledger).to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "one-to-one"):
            zenodo.measurements(self.root)

    def test_schedule_compares_every_assignment_by_id(self):
        out = self.root / "tables"
        out.mkdir()
        base = dict(split_mode="random", repeat=0, availability=1.0)
        seeds = pd.DataFrame([dict(base, inner_partition_seed=24)])
        for directory in [self.root, out]:
            seeds.to_csv(directory / zenodo.SEEDS, index=False)
        roles = pd.DataFrame([dict(base, Record_ID=rid, inner_validation_fold=i)
                              for i, rid in enumerate(["a", "b"])])
        roles.to_csv(self.root / zenodo.ROLES, index=False)
        dest = out / (zenodo.ROLES + ".gz")
        roles.iloc[::-1].to_csv(dest, index=False)
        zenodo.verify_schedule(self.root, out)
        roles.loc[0, "inner_validation_fold"] = 2
        roles.to_csv(dest, index=False)
        with self.assertRaisesRegex(ValueError, "differs"):
            zenodo.verify_schedule(self.root, out)


if __name__ == "__main__":
    unittest.main()
