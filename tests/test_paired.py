"""Small, synthetic examples for signed HTL minus TO comparisons."""
from pathlib import Path
import math
import tempfile
import unittest

import numpy as np
import pandas as pd

from sfrc_training.paired import summarize_pairs


def examples():
    rows = []
    for repeat, (shift, ratio) in enumerate(zip([1, 2, 3, 0], [1, 2, 3, 4])):
        key = dict(split_mode="random", availability=1.0, group="Group1", family="RF",
                   target="Vu_kN", repeat=repeat, n_train=20, n_test=ratio * 2,
                   test_hash=f"test-{repeat}")
        rows.append(dict(**key, variant="TO", R2=0.0, RMSE=10, MAE=2))
        rows.append(dict(**key, variant="HTL", R2=shift / 8, RMSE=10 - shift, MAE=2))
    return pd.DataFrame(rows)


class PairedTests(unittest.TestCase):
    def summarize(self, frame):
        with tempfile.TemporaryDirectory() as tmp:
            tables = Path(tmp) / "tables"
            tables.mkdir()
            frame.to_csv(tables / "metrics_by_split.csv", index=False)
            summarize_pairs(Path(tmp))
            return pd.read_csv(tables / "paired_HTL_minus_TO.csv")

    def test_signs_ties_intervals_and_two_sided_wilcoxon(self):
        z = self.summarize(examples().sample(frac=1, random_state=11)).set_index("metric")
        rmse = z.loc["RMSE"]
        self.assertEqual((rmse.n_pairs, rmse.htl_wins, rmse.ties, rmse.htl_losses), (4, 3, 1, 0))
        self.assertAlmostEqual(rmse.delta_mean, -1.5)
        self.assertAlmostEqual(rmse.delta_sd, math.sqrt(5 / 3))
        self.assertAlmostEqual(rmse.mean_test_train_ratio, 0.25)
        half = 3.182446305284263 * math.sqrt((1 / 4 + 0.25) * 5 / 3)
        self.assertAlmostEqual(rmse.corrected_ci_low, -1.5 - half)
        self.assertAlmostEqual(rmse.corrected_ci_high, -1.5 + half)
        self.assertEqual(rmse.n_nonzero, 3)
        self.assertAlmostEqual(rmse.wilcoxon_p_unadjusted, 0.25)
        self.assertEqual(z.loc["R2"].htl_wins, 3)
        self.assertAlmostEqual(z.loc["R2"].delta_mean, 1.5 / 8)
        self.assertEqual(z.loc["MAE"].inference_status, "all_ties")
        self.assertTrue(np.isnan(z.loc["MAE"].wilcoxon_p_unadjusted))
        self.assertEqual(z.loc["MAE"].corrected_ci_high, 0)

    def test_single_repeat_has_no_interval_or_p(self):
        rows = self.summarize(examples().iloc[:2])
        self.assertTrue((rows.inference_status == "single_repeat").all())
        self.assertTrue(rows[["delta_sd", "corrected_ci_high", "corrected_ci_low",
                              "wilcoxon_p_unadjusted"]].isna().all().all())

    def test_distinct_groups_stay_separate(self):
        frame = examples()
        other = frame.assign(group="Group2", variant=frame.variant.replace({"HTL": "TO", "TO": "HTL"}))
        rows = self.summarize(pd.concat([frame, other]))
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows.loc[(rows.group == "Group2") & (rows.metric == "RMSE"),
                                  "htl_losses"].item(), 3)

    def test_holm_families_and_improvement_sign(self):
        frames = [examples().assign(family=f) for f in ("XGB", "RF", "GBT")]
        out = self.summarize(pd.concat(frames))
        self.assertTrue((out.holm_family_size == 3).all())
        self.assertTrue((out.loc[out.metric == "MAE", "p_resampling_Holm"] == 1).all())
        rmse = out.loc[out.metric == "RMSE"]
        np.testing.assert_allclose(rmse.improvement_mean, -rmse.delta_mean)
        np.testing.assert_allclose(rmse.p_resampling_Holm, np.minimum(1, 3 * rmse.p_resampling_unadjusted))
        self.assertTrue((rmse.wilcoxon_p_unadjusted == 0.25).all())

    def test_rejects_mismatched_and_invalid_pairs(self):
        frame = examples()
        invalid = [frame.iloc[1:], frame.drop(index=[2, 3]),
                   pd.concat([frame, frame.iloc[:1]]), frame.drop(columns="MAE")]
        for column, value in [("n_train", 30), ("n_test", 0), ("test_hash", "other"),
                              ("RMSE", np.inf), ("R2", np.nan), ("variant", "wrong")]:
            subset = frame.copy()
            if column == "RMSE":
                subset[column] = subset[column].astype(float)
            subset.loc[0, column] = value
            invalid.append(subset)
        for idx, data in enumerate(invalid):
            with self.subTest(idx=idx), self.assertRaises(ValueError):
                self.summarize(data)


if __name__ == "__main__":
    unittest.main()
