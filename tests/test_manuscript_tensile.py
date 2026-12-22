"""Synthetic Table B1 and R4 checks. No experimental data or fitted models."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from manuscript_tensile import candidates, diagnostics, main


def synthetic():
    beams = pd.DataFrame(dict(Record_ID=["001", "1", "NA", "004"], fc_MPa=[36.0] * 4,
                              Vf_pct=[0.75] * 4, AR=[80] * 4, RI=[0.6] * 4,
                              fsp_observed=[True, True, False, True],
                              fr_observed=[False, True, False, True]))
    tr = (0.63 + 0.288*0.6)*math.sqrt((36-1.02*0.6)/(0.84+0.046*0.6)) + 0.052*0.6
    beams["fsp_MPa"] = [tr, tr, tr, 5.04]
    beams["fr_MPa"] = [6., 6., 6., 7.3914]
    splits = []
    for repeat, order in enumerate([[0, 1, 3], [3, 0, 1]]):
        for a in [0.5, 1.0]:
            for i, name in enumerate(beams.Record_ID):
                role = ("test" if order[-1] == i else "train" if i in order[:int(2*a)]
                        else "unused_training_pool")
                splits.append(dict(split_mode="study", repeat=repeat, availability=a,
                                   Record_ID=name, outer_role=role))
    return beams, pd.DataFrame(splits).sample(frac=1, random_state=8)


class TensileTests(unittest.TestCase):
    def test_equations(self):
        b, _ = synthetic()
        e = candidates(b)
        self.assertAlmostEqual(e["fsp"]["TR_SPLIT"][0], b.fsp_MPa[0])
        self.assertAlmostEqual(e["fsp"]["MUSMAR"][0], 5.04)
        self.assertAlmostEqual(e["fsp"]["SONG_HWANG_ADAPTED"][0],
                               .63 * math.sqrt(36-15.12*.75+4.71*.75**2)+3.01*.75-.02*.75**2)
        self.assertAlmostEqual(e["fr"]["TADEPALLI"][0], 6.)
        self.assertAlmostEqual(e["fr"]["MODIFIED_ADDITIVE"][0], 7.3914)
        self.assertAlmostEqual(e["fr"]["TR_FLEXURAL"][0],
                               (0.97+.295*.6)*math.sqrt((36-1.02*.6)/(.84+.046*.6))+1.117*.6)

    def test_cli_missing_property_joint_and_no_overwrite(self):
        b, a = synthetic()
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "input").mkdir()
            (p / "tables").mkdir()
            b.to_csv(p / "input/frozen_model_inputs.csv", index=False)
            a.to_csv(p / "tables/outer_and_inner_assignments.csv.gz", index=False)
            args = ["--results", tmp, "--out", str(p / "check")]
            main(args)
            with self.assertRaises(FileExistsError):
                main(args)
            freq = pd.read_csv(p / "check/table_R4b.csv").set_index("scope")
            self.assertEqual(freq.loc["all_available", ["fsp_eligible", "fr_eligible",
                             "both_eligible","both_fixed_best"]].tolist(), [4, 3, 3, 1])
            self.assertEqual(freq.loc["100%", "both_eligible"], 2)
            table = pd.read_csv(p / "check/table_B1_R4a.csv")
            self.assertEqual(table.n.tolist(), [3, 3, 3, 2, 2, 2])
            self.assertAlmostEqual(table.iloc[0].RMSE_MPa, abs(b.fsp_MPa[0]-5.04)/math.sqrt(3))
            self.assertAlmostEqual(table.iloc[0].R2, -0.5)
            self.assertEqual(pd.read_csv(p / "check/fixed_equation_check.csv").n_mismatch.sum(), 0)

    def test_test_imputed_and_unused_values_never_enter_training_rankings(self):
        b, a = synthetic()
        a = a[(a.repeat == 0) & (a.availability == 0.5)]
        before = diagnostics(b, a)
        b.loc[[1, 2, 3], ["fsp_MPa", "fr_MPa"]] = 100.
        after = diagnostics(b, a)
        pd.testing.assert_frame_equal(before["tensile_rankings.csv"], after["tensile_rankings.csv"])
        self.assertEqual(after["fixed_equation_check.csv"].n_mismatch.sum(), 2)
        self.assertEqual(after["table_R4b.csv"].both_eligible.item(), 0)

    def test_invalid_inputs(self):
        b, a = synthetic()
        for bad, assignments in [(b.assign(RI=60.), a), (b.assign(fr_observed="unknown"), a),
                                 (b, a.iloc[1:]), (b, pd.concat([a, a.iloc[:1]]))]:
            with self.assertRaises(ValueError):
                diagnostics(bad, assignments)


if __name__ == "__main__":
    unittest.main()
