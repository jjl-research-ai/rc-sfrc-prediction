"""Synthetic tests for held-out capacity summaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd

from manuscript_errors import diagnostics, main


def fixture():
    b = pd.DataFrame(dict(Record_ID=["001", "1", "NA", "X"], b_mm=[200]*4,
                          d_mm=[200, 300, 600, 900], fc_MPa=[35, 40, 60, 80],
                          Vf_pct=[.5, .75, 1., 1.5], a_over_d=[2., 2., 2.5, 3.],
                          Vu_kN=[200, 300, 400, 500]))
    rows = []
    for rep, ix in enumerate(([0, 1, 2], [0, 2, 3])):
        for i in ix:
            y = b.Vu_kN[i]
            for g in ["Group1", "Group2"]:
                for share in [.5, 1.]:
                    for v in ["TO", "HTL"]:
                        info = dict(split_mode="random", group=g, family="XGB", availability=share,
                                    repeat=rep, variant=v, Record_ID=b.Record_ID[i])
                        err = 20 if v == "TO" else (-10 if rep == 0 else 5)
                        rows.append(dict(**info, target="Vu_kN", actual=y, predicted=y+err))
                        if v == "HTL" and share == 1 and g == "Group2":
                            scale = b.b_mm[i]*b.d_mm[i]/1000
                            rows.append(dict(**info, target="tau_u_MPa", actual=y/scale, predicted=(y-2)/scale))
    return b, pd.DataFrame(rows).sample(frac=1, random_state=11)


class ErrorTests(unittest.TestCase):
    def test_routes_and_thresholds(self):
        out = diagnostics(*fixture())
        s = out["table_S13.csv"].set_index("route")
        self.assertAlmostEqual(s.loc["direct", "RMSE_mean"], 7.5)
        self.assertAlmostEqual(s.loc["direct", "RMSE_SD"], np.std([10, 5], ddof=1))
        self.assertAlmostEqual(s.loc["converted", "RMSE_mean"], 2)
        self.assertAlmostEqual(out["fig8_metrics.csv"].RMSE.iloc[0], np.sqrt((2*2.5**2+100+25)/4))
        self.assertEqual(out["table_S26.csv"].n.tolist(), [1]*8+[0]+[1]*4+[4])
        high = out["table_S27.csv"].iloc[-1]
        self.assertEqual((high.n, high.n_under, high.mean_signed_error), (2, 1, 1.25))
        self.assertAlmostEqual(high.MAPE_pct, (2.5/400+5/500)*50)
        self.assertAlmostEqual(high.SSE_share_pct, 100*31.25/137.5)
        self.assertEqual(out["table_R12.csv"].n.tolist(), [4,2,2]*2)
        self.assertTrue((out["table_R13.csv"].HTL_wins == 2).all())
        self.assertEqual(out["section_5_3_by_split.csv"].n.tolist(), [3,3,2,2])

    def test_cli(self):
        b, a = fixture()
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p/"input").mkdir()
            (p/"tables").mkdir()
            b.to_csv(p/"input/frozen_model_inputs.csv", index=False)
            a.to_csv(p/"tables/heldout_predictions.csv.gz", index=False)
            argv = ["--results", tmp, "--out", str(p/"out")]
            main(argv)
            self.assertTrue((p/"out/table_S13.csv").is_file())
            with self.assertRaises(FileExistsError):
                main(argv)

    def test_duplicate_missing_inconsistent(self):
        b, a = fixture()
        for bad in (pd.concat([a,a.iloc[:1]]), a.iloc[1:], a.assign(actual=2)):
            with self.assertRaises(ValueError):
                diagnostics(b,bad)


if __name__ == "__main__":
    unittest.main()
