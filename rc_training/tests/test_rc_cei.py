"""Synthetic RC selection tests. No study files or fitted models are used."""
import math
import unittest

from train_rc_cei import check_inputs, fold_metrics, rank_candidates, FAMILIES


TARGETS = ("Vu_kN", "tau_u_MPa")


def candidate_rows():
    """Generate five folds with unequal scales and a different winner per target."""
    rows = []
    for target, winner in zip(TARGETS, ("RF", "XGB")):
        for family in FAMILIES:
            for fold, scale in enumerate((1, 2, 3, 4, 5)):
                y = [v * scale for v in (0, 2, 4, 6)]
                # One large error per fold gives a lower average CEI but worse
                # mean R² than the competing forecasts with uniform errors.
                if family == winner:
                    errors = [0, 0, 0, (3, 3, 4, 4, 6)[fold]]
                else:
                    errors = [1.6] * 4
                pred = [v + e * scale for v, e in zip(y, errors)]
                rows.append(dict(family=family, target=target, fold=fold,
                                 **fold_metrics(y, pred)))
    return rows


class TestRCInputs(unittest.TestCase):
    def test_export_with_missing_and_supplied_stresses(self):
        header = "Record_ID,Reference_ID,b_mm,d_mm,a_over_d,fc_prime_MPa,rho_pct,Vu_kN"
        rows = [f"{i:03},S,200,300,3,42.7,2,{70 + i}" for i in range(10)]
        folds = "Record_ID,Study_Key,fold\n" + "".join(f"{i:03},S,{i % 5}\n" for i in reversed(range(10)))
        rc, labels = check_inputs("\n".join([header, *rows]).encode(), folds.encode())
        self.assertEqual(list(labels), list(range(5)) * 2)
        self.assertEqual(rc.loc["000", "tau_u_MPa"], 1.16666666667)
        self.assertEqual(rc.loc["000", "fc_MPa"], 42.7)
        partial = [header + ",tau_u_MPa", rows[0] + ",1.1666666666661",
                   *(row + "," for row in rows[1:])]
        mixed, _ = check_inputs("\n".join(partial).encode(), folds.encode())
        self.assertEqual(mixed.loc["000", "tau_u_MPa"], 1.1666666666661)
        self.assertTrue(mixed.iloc[1:].equals(rc.iloc[1:]))
        invalid = "\n".join([header, *rows]).replace("200,300", "200,0", 1)
        with self.assertRaisesRegex(ValueError, "positive"):
            check_inputs(invalid.encode(), folds.encode())
        fiber = [header + ",Vf_pct", *(row + ",1.0" for row in rows)]
        with self.assertRaisesRegex(ValueError, "Vf_pct"):
            check_inputs("\n".join(fiber).encode(), folds.encode())


class TestFoldMetrics(unittest.TestCase):
    def test_equal_weights_and_population_standard_deviation(self):
        m = fold_metrics([0, 2, 4, 6], [0, 2, 4, 10])
        self.assertAlmostEqual(m["RMSE"], 2)
        self.assertAlmostEqual(m["MAE"], 1)
        self.assertAlmostEqual(m["R2"], 0.2)
        self.assertAlmostEqual(m["CEI"], 1.5 / math.sqrt(5))

    def test_invalid_folds_are_rejected(self):
        for y, p in [([3, 3], [3, 4]), ([1, math.nan], [1, 2]),
                     ([1, 2], [math.inf, 2]), ([1, 2], [1])]:
            with self.subTest(y=y, pred=p), self.assertRaises(ValueError):
                fold_metrics(y, p)


class TestSourceSelection(unittest.TestCase):
    def test_minimum_mean_fold_cei_wins_for_each_response(self):
        self.assertEqual(set(FAMILIES), {"ET", "RF", "XGB", "GBT", "LGBM"})
        summary = rank_candidates(candidate_rows()[::-1])
        for target, winner in zip(TARGETS, ("RF", "XGB")):
            group = [s for s in summary if s["target"] == target]
            self.assertEqual(sorted(s["selection_rank"] for s in group), [1, 2, 3, 4, 5])
            selected, = [s for s in group if s["selected"]]
            self.assertEqual((selected["family"], selected["selection_rank"]), (winner, 1))
            self.assertAlmostEqual(selected["CEI_mean"], 1.5 / math.sqrt(5))
            self.assertAlmostEqual(selected["R2_mean"], 0.14)
            self.assertLess(selected["R2_mean"], max(s["R2_mean"] for s in group))

    def test_ties_use_higher_mean_r2_then_alphabetical_family(self):
        rows = candidate_rows()
        for row in rows:
            # All CEIs match exactly. The last fold breaks the R² tie for
            # RF and XGB, so alphabetical order must put RF first.
            better = row["family"] in ("RF", "XGB") and row["fold"] == 4
            p = [1.5, 3.5, 5.5, 7.5] if better else [0, 2, 4, 10]
            row.update(fold_metrics([0, 2, 4, 6], p))
        summary = rank_candidates(rows[::-1])
        for target in TARGETS:
            group = [s for s in summary if s["target"] == target]
            order = sorted(group, key=lambda s: s["selection_rank"])
            self.assertEqual([s["family"] for s in order], ["RF", "XGB", "ET", "GBT", "LGBM"])

    def test_incomplete_duplicate_or_invalid_grid_rejected(self):
        rows = candidate_rows()
        for bad_grid in (rows[1:], rows + [rows[0]], [rows[1]] + rows[1:]):
            with self.subTest(size=len(bad_grid)), self.assertRaises(ValueError):
                rank_candidates(bad_grid)
        for field, value in (("fold", 5), ("family", "unknown"), ("target", "unknown"),
                             ("CEI", math.nan), ("R2", math.inf),
                             ("RMSE", -math.inf), ("MAE", math.nan)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                rank_candidates([dict(rows[0], **{field: value})] + rows[1:])


if __name__ == "__main__":
    unittest.main()
