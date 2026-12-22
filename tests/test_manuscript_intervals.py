"""Checks for the supplementary random-holdout summaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from manuscript_intervals import main, OUTPUT, summarize


def data(n=3):
    return pd.DataFrame([dict(split_mode="random", group="Group1", target="Vu_kN", family="RF",
                              availability=.1, variant="TO", repeat=i, n_train=16, n_test=68,
                              R2=.99-.01*i, RMSE=float(i), MAE=.8*i) for i in range(n)])


class IntervalTests(unittest.TestCase):
    def test_original_and_reduced_repeat_counts(self):
        for n, critical in [(25, 2.063898561628), (3, 4.302652729696)]:
            f = data(n)
            result = summarize(pd.concat([f, f.assign(split_mode="study", RMSE=1000.)]))
            self.assertEqual(result.metric.tolist(), ["R2", "RMSE", "MAE"])
            s = result.iloc[1]
            mean, sd = (n-1)/2, np.sqrt(n*(n+1)/12)
            half = critical * np.sqrt(1/n + 68/16)*sd
            self.assertAlmostEqual(s["mean"], mean)
            self.assertAlmostEqual(s.sample_SD, sd)
            self.assertAlmostEqual(s.lower_95, mean-half)
            self.assertAlmostEqual(s.upper_95, mean+half)
            self.assertLess(s.lower_95, 0)
            self.assertGreater(result.iloc[0].upper_95, 1)
        self.assertTrue(summarize(data(1)).lower_95.isna().all())

    def test_table_numbers_and_cli(self):
        rows = [data().assign(group=g, target=t, family=f)
                for g in ("Group1", "Group2") for t in ("Vu_kN", "tau_u_MPa")
                for f in ("RF", "GBT", "XGB", "ET")]
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "tables").mkdir()
            pd.concat(rows).to_csv(root / "tables/metrics_by_split.csv", index=False)
            args = ["--results", d, "--out", str(root / "out")]
            main(args)
            with self.assertRaises(FileExistsError):
                main(args)
            answer = pd.read_csv(root / "out" / OUTPUT)
            self.assertEqual(answer.table.unique().tolist(), [f"S{i}" for i in range(1, 18) if i != 13])
            self.assertEqual(answer[answer.table == "S9"].family.iloc[0], "XGB")
            self.assertEqual(answer[answer.table == "S17"].family.iloc[0], "ET")

    def test_invalid_schedules(self):
        f = data()
        for bad in [pd.concat([f,f.iloc[:1]]), f.assign(n_train=[16,17,16]), f.drop(index=1),
                    pd.concat([f, f.iloc[:2].assign(variant="HTL")])]:
            with self.assertRaises(ValueError):
                summarize(bad)


if __name__ == "__main__":
    unittest.main()
