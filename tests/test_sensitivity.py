"""Synthetic checks of the S28–S30 tensile equations, nested CV and restricted refits."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from rc_sfrc.preprocessing import complete
from sfrc_training import sensitivity as s


class SensitivityTests(unittest.TestCase):
    def test_fixed_equations_agree_with_the_prediction_workflow(self):
        beams = pd.DataFrame(dict(fc_MPa=[35., 50., 42.], AR=[60., 45., 75.],
                                  Vf_pct=[1., 2., 0.5], fsp_MPa=np.nan, fr_MPa=np.nan))
        values = s.equations(beams)
        completed = complete(beams)
        np.testing.assert_array_equal(values["fsp_MPa"]["T"], completed.fsp_MPa)
        np.testing.assert_array_equal(values["fr_MPa"]["Tadepalli"], completed.fr_MPa)
        self.assertAlmostEqual(values["fsp_MPa"]["M"][0], (.6 + .4 * .6) * np.sqrt(35))
        self.assertAlmostEqual(values["fsp_MPa"]["S"][0], .63 * np.sqrt(35 - 15.12 + 4.71) + 2.99)

    def test_selection_uses_only_training_measurements(self):
        beams = pd.DataFrame(dict(fsp_observed=[True, True, False, True],
                                  fsp_MPa=[2., 4., 100., 90.]))
        values = {"fsp_MPa": {"T": np.array([2., 4., 6., 8.]),
                              "M": np.array([1., 3., 100., 90.])}}
        history = []
        choice = s.select_equations(beams, np.array([0, 1, 2]), values, 0, "outer", history)
        self.assertEqual(choice, {"fsp_MPa": "T"})
        self.assertEqual([r["n_observed"] for r in history], [2, 2])
        result = s.fill_datasets(beams, values, choice)
        self.assertEqual(result.fsp_MPa.tolist(), [2., 4., 6., 90.])
        self.assertEqual(beams.fsp_MPa.iloc[2], 100.)
        with self.assertRaises(ValueError):
            s.select_equations(beams, np.array([0, 2]), values, 0, "inner_0", [])

    def test_restricted_indices_keep_original_order_and_fold_membership(self):
        tr, te = np.array([3, 6, 4, 0, 2, 5]), np.array([1, 7, 8])
        retain = np.array([True, False, True, True, True, True, False, True, True])
        folds = [(np.array([0, 1, 3]), np.array([2, 4, 5])),
                 (np.array([2, 4, 5]), np.array([0, 1, 3]))]
        train, test, reduced = s.restrict(tr, te, folds, retain)
        self.assertEqual(train.tolist(), [3, 4, 0, 2, 5])
        self.assertEqual(test.tolist(), [7, 8])
        for (it, iv), (new_it, new_iv) in zip(folds, reduced):
            np.testing.assert_array_equal(train[new_it], tr[it][retain[tr[it]]])
            np.testing.assert_array_equal(train[new_iv], tr[iv][retain[tr[iv]]])

    def test_nested_matrices_and_final_refit_are_separate(self):
        fits, predictions = [], []

        class Estimator:
            def set_params(self, **params):
                self.offset = params["offset"]
                return self

            def fit(self, x, y):
                fits.append(x[:, 1].tolist())

            def predict(self, x):
                predictions.append(x[:, 1].tolist())
                return x[:, 0] + self.offset

        y = np.arange(6, dtype=float)
        outer, one, two = [np.column_stack([y, np.full(len(y), n)]) for n in [0, 1, 2]]
        tr = np.array([5, 2, 0, 1])
        folds = [(np.array([0, 1]), np.array([2, 3])), (np.array([2, 3]), np.array([0, 1]))]
        with patch.object(s.modeling, "estimator", side_effect=lambda *args: Estimator()):
            _, winner, scores = s.fit_nested([one, two], outer, tr, folds, y, 7,
                                             [{"offset": 1.}, {"offset": 0.}])
        self.assertEqual(fits, [[1, 1], [2, 2]] * 2 + [[0, 0, 0, 0]])
        self.assertEqual(predictions, [[1, 1], [2, 2]] * 2)
        self.assertEqual(winner, 1)
        self.assertEqual(len(scores), 4)


if __name__ == "__main__":
    unittest.main()
