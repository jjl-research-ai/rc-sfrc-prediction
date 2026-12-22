"""Small synthetic checks for nested evaluation and paired output tables."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from sfrc_training.evaluation import evaluate, partition, validate_evaluation


def beams():
    j = np.arange(60)
    return pd.DataFrame({
        "Record_ID": [f"{i:04d}" for i in j],
        "Study_Key": [f"S{i // 5}" for i in j],
        "b_mm": 200 + j, "d_mm": 310 + 2 * j, "a_over_d": 2.5 + j / 50,
        "fc_MPa": 25 + j, "rho_pct": 2., "Vf_pct": 0.75, "AR": 60., "RI": 0.45,
        "Vu_kN": 65 + j, "__source_Vu_kN": 52 + 0.9 * j,
    })


def config():
    return dict(seed=20261017, repeats=2, availabilities=[0.5, 1.0],
                training_pool_share=0.7, inner_folds=3, split_modes=["random", "study"],
                targets=["Vu_kN"], groups=["Group1"], families=["RF"],
                candidates={"RF": [{"n_estimators": 2}, {"n_estimators": 2, "max_depth": 2}]})


class HoldoutTests(unittest.TestCase):
    def test_nested_subsets_and_disjoint_studies(self):
        df = beams().drop(columns="__source_Vu_kN")
        cfg = config()
        validate_evaluation(df, cfg)
        for mode in cfg["split_modes"]:
            pool, tr, te, folds, sig = partition(df, mode, 0, 0.5, cfg)
            _, full, test, _, _ = partition(df, mode, 0, 1., cfg)
            self.assertTrue(np.array_equal(tr, full[:len(tr)]))
            self.assertTrue(np.array_equal(test, te))
            self.assertFalse(set(tr) & set(te))
            self.assertEqual(len(sig), 64)
            if mode == "study":
                labels = df.Study_Key.to_numpy()
                self.assertFalse(set(labels[pool]) & set(labels[te]))
                for fit, valid in folds:
                    self.assertFalse(set(labels[tr[fit]]) & set(labels[tr[valid]]))

    def test_invalid_splits_fail_before_fit(self):
        with self.assertRaisesRegex(ValueError, "training rows"):
            validate_evaluation(beams().iloc[:10], config())
        with self.assertRaisesRegex(ValueError, "Study_Key"):
            validate_evaluation(beams().drop(columns="Study_Key"), config())
        with self.assertRaisesRegex(ValueError, "distinct"):
            validate_evaluation(beams().assign(Vu_kN=1), config())

    def test_paired_tables_and_held_out_means(self):
        cfg = config() | dict(split_modes=["random"], availabilities=[1.])
        with tempfile.TemporaryDirectory() as folder:
            evaluate(beams(), cfg, folder)
            tables = Path(folder) / "tables"
            metrics = pd.read_csv(tables / "metrics_by_split.csv")
            self.assertEqual(len(metrics), 4)
            for _, rows in metrics.groupby("repeat"):
                self.assertEqual(set(rows.variant), {"TO", "HTL"})
                for key in ["train_hash", "test_hash", "inner_split_hash", "estimator_seed"]:
                    self.assertEqual(rows[key].nunique(), 1)
            text = {"Record_ID": str}
            actual = pd.read_csv(tables / "heldout_predictions.csv.gz", dtype=text)
            roles = pd.read_csv(tables / "outer_and_inner_assignments.csv.gz", dtype=text)
            self.assertTrue(actual.Record_ID.str.len().eq(4).all())
            joined = actual.merge(roles, on=["repeat", "Record_ID"], how="left", validate="many_to_one")
            self.assertTrue(joined.outer_role.eq("test").all())
            self.assertTrue(actual.loc[actual.variant == "TO", "source_pred"].isna().all())
            self.assertTrue(actual.loc[actual.variant == "HTL", "source_pred"].notna().all())
            keys = ["variant", "Record_ID"]
            expected = actual.groupby(keys).predicted.agg(["mean", "size"])
            avg = pd.read_csv(tables / "OOS_averaged_predictions_DIAGNOSTIC.csv.gz", dtype=text)
            avg = avg.set_index(keys).sort_index()
            self.assertTrue(avg.index.equals(expected.index))
            np.testing.assert_allclose(avg.predicted, expected["mean"])
            np.testing.assert_array_equal(avg.n_heldout_predictions, expected["size"])
            summary = pd.read_csv(tables / "metrics_mean_SD.csv")
            self.assertTrue(summary.RMSE_count.eq(2).all())
            self.assertTrue(summary.RMSE_std.notna().all())


if __name__ == "__main__":
    unittest.main()
