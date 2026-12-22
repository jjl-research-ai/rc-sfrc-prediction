"""Synthetic tests of single-holdout SHAP exports, independent of research data."""
from pathlib import Path
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from xgboost import DMatrix, XGBRegressor

import explain_shap as es
import train
from rc_sfrc.preprocessing import BASE, TENSILE, sha
from sfrc_training.evaluation import evaluate
from sfrc_training.inputs import read_beams


class ShapTests(unittest.TestCase):
    def test_importance_absolute_values_max_scaling_and_ties(self):
        table = es.importance(["a", "b", "c"], np.array([[1., -2., 4.], [-1., 2., 0.]]))
        self.assertEqual(table.feature.tolist(), ["b", "c", "a"])
        self.assertEqual(table["rank"].tolist(), [1, 1, 3])
        np.testing.assert_allclose(table.mean_abs_shap, [2, 2, 1])
        np.testing.assert_allclose(table.normalized_importance, [1, 1, .5])

    def test_no_division_by_zero_for_a_constant_model(self):
        table = es.importance(["a", "b"], np.zeros((4, 2)))
        self.assertTrue(table.normalized_importance.eq(0).all())

    def test_signed_values_agree_with_native_tree_contributions(self):
        x = np.random.default_rng(15).normal(size=(60, 3))
        y = 5 + 3 * x[:, 0] - 2 * x[:, 1]
        model = XGBRegressor(n_estimators=10, n_jobs=1).fit(x[:40], y[:40])
        x = x[40:]
        expected = model.get_booster().predict(DMatrix(x, nthread=1), pred_contribs=True)
        rows, _ = es.explain(model, x, model.predict(x), range(len(x)), ["a", "b", "c"],
                             dict(target="Vu_kN"))
        np.testing.assert_allclose(rows.shap_value.to_numpy().reshape(x.shape), expected[:, :-1])
        np.testing.assert_allclose(rows.base_value.to_numpy()[::3], expected[:, -1])
        with self.assertRaisesRegex(ValueError, "reconstruct"):
            es.explain(model, x, model.predict(x) + 10, range(len(x)), ["a", "b", "c"],
                       dict(target="Vu_kN"))

    def test_refuse_mismatched_saved_predictions(self):
        index = pd.MultiIndex.from_product([["Group1"], ["Vu_kN"], ["01", "02"]],
                                           names=["group", "target", "Record_ID"])
        saved = pd.Series([8., 12.], index=index)
        es.verify_holdout(saved, "Group1", "Vu_kN", ["02", "01"], [12., 8.])
        for bad_ids in (["02", "01"], ["03", "02"]):
            with self.assertRaisesRegex(ValueError, "predictions differ"):
                es.verify_holdout(saved, "Group1", "Vu_kN", bad_ids, [8., 12.])


class ExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.run_dir = run = Path(temp.name)
        for name in ["models", "data", "source_selection"]:
            (run / name).mkdir()
        rc = read_beams(train.HERE / "examples/RC_example.csv", "RC")
        rc.loc[0:1, "Record_ID"] = ["0001", "NA"]
        (run / "data/RC.csv").write_bytes(train.table_bytes(rc))
        hashes = {}
        with threadpool_limits(limits=1):
            for t in es.TARGETS:
                model = make_pipeline(SimpleImputer(strategy="median"),
                                      HistGradientBoostingRegressor(max_iter=6, random_state=42))
                model.fit(rc[BASE], rc[t])
                path = run / "models" / f"RC_locked_{t}.joblib"
                joblib.dump(model, path)
                hashes[t] = sha(path)
        families = {t: "GBT" for t in es.TARGETS}
        train.rc.write_json(run / "source_selection/selection_lock.json",
                            dict(state="LOCKED", features=BASE, selected_families=families,
                                 models=hashes, rc_data_sha256=sha(run / "data/RC.csv")))
        df = read_beams(train.HERE / "examples/SFRC_example.csv", "SFRC")
        frozen, _ = train.add_source_predictions(df, run)
        cfg = train.settings(train.parse_args(["--demo", "--evaluate", "--repeats", "1"]))
        cfg.update(families=["XGB"], candidates={"XGB": [{"n_estimators": 5}]},
                   source_families=families, synthetic_example=True,
                   normalized_input_sha256=sha(run / "input/frozen_model_inputs.csv"))
        train.rc.write_json(run / "run_config.json", cfg)
        evaluate(frozen, cfg, run)
        train.rc.write_json(run / "complete.json", dict(state="COMPLETE",
                            run_config_sha256=sha(run / "run_config.json")))

    def test_export_on_heldout_rows_only(self):
        out = self.run_dir / "export"
        es.main(["--run", str(self.run_dir), "--out", str(out)])
        self.assertEqual({p.name for p in out.iterdir()},
                         {"shap_values.csv", "feature_importance.csv", "metadata.json"})
        self.assertTrue(es.read_json(out / "metadata.json")["verified_against_saved_holdout"])
        data = es.read_rows(out / "shap_values.csv")
        scores = es.read_rows(out / "feature_importance.csv")
        roles = es.read_rows(self.run_dir / "tables/outer_and_inner_assignments.csv.gz")
        ids = set(roles.loc[roles.outer_role == "test", "Record_ID"])
        rc = data[data.group == "RC"]
        self.assertTrue({"0001", "NA"}.issubset(set(rc.Record_ID)))
        self.assertEqual(set(rc.target), {"tau_u_MPa"})
        self.assertEqual(set(rc.feature), set(BASE))
        self.assertTrue(rc["sample"].eq("RC_fit").all())
        target = data[data.model == "HTL-XGB"]
        self.assertEqual(len(target), len(ids) * (9 + 11) * 2)
        for (group, t), rows in target.groupby(["group", "target"]):
            self.assertEqual(set(rows.Record_ID), ids)
            self.assertEqual(set(rows.output_unit), {es.UNITS[t]})
            self.assertEqual(set(rows.feature) & set(TENSILE), set(TENSILE) if group == "Group2" else set())
            self.assertIn("source_pred", rows.feature.to_list())
        self.assertEqual(len(scores), 45)
        for (group, t), part in data.groupby(["group", "target"]):
            per_row = part.groupby("Record_ID")
            np.testing.assert_allclose(per_row.base_value.first() + per_row.shap_value.sum(),
                                       per_row.predicted.first(), rtol=1e-5, atol=1e-6)
            means = part.shap_value.abs().groupby(part.feature).mean()
            summary = scores[(scores.group == group) & (scores.target == t)].set_index("feature")
            np.testing.assert_allclose(summary.loc[means.index].mean_abs_shap, means)
            np.testing.assert_allclose(summary.loc[means.index].normalized_importance, means / means.max())

    def test_explain_source_on_same_test_set(self):
        out = self.run_dir / "alternative"
        es.main(["--run", str(self.run_dir), "--out", str(out), "--source-sample", "sfrc-test"])
        rows = es.read_rows(out / "shap_values.csv")
        self.assertEqual(set(rows["sample"]), {"SFRC_test"})
        self.assertEqual(set(rows[rows.group == "RC"].Record_ID), set(rows[rows.group == "Group2"].Record_ID))

    def test_invalid_repeat_or_existing_folder(self):
        out = self.run_dir / "unused"
        for r in (-1, 1):
            with self.assertRaisesRegex(ValueError, "repeat"):
                es.export(self.run_dir, out, r, "rc")
        self.assertFalse(out.exists())
        with self.assertRaisesRegex(ValueError, "already exists"):
            es.export(self.run_dir, self.run_dir, 0, "rc")


if __name__ == "__main__":
    unittest.main()
