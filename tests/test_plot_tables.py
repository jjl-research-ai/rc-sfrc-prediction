"""Plotting checks using only synthetic saved predictions and split summaries."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pandas as pd

if find_spec("matplotlib"):
    import plot_target as plots
else:
    plots = None


def synthetic_tables():
    predictions, summary = [], []
    for family, variant, fraction in product(("RF", "XGB", "GBT", "ET"), ("HTL", "TO"), (.4, .75)):
        group = dict(family=family, variant=variant, availability=fraction,
                     split_mode="random", group="Group2", target="Vu_kN")
        for i, record in enumerate(("01", "1", "NA")):
            predictions.append(dict(group, Record_ID=record, actual=10+i,
                                    predicted=11+i, n_total=5, n_heldout_predictions=1))
        row = group.copy()
        for name in ("R2", "RMSE", "MAE"):
            row[name + "_mean"] = .5
            row[name + "_std"] = float("nan")
            row[name + "_count"] = 1
        summary.append(row)
    return pd.DataFrame(predictions), pd.DataFrame(summary)


@unittest.skipIf(plots is None, "Plotting dependencies are optional")
class PlotChecks(unittest.TestCase):
    def test_partial_coverage_one_repeat_and_ids(self):
        frame, curves = synthetic_tables()
        with tempfile.TemporaryDirectory() as folder:
            tables = Path(folder) / "tables"
            tables.mkdir()
            frame.to_csv(tables / "OOS_averaged_predictions_DIAGNOSTIC.csv.gz", index=False)
            curves.to_csv(tables / "metrics_mean_SD.csv", index=False)
            warnings = io.StringIO()
            with patch.object(plots, "save", lambda fig, *_: plots.plt.close(fig)), \
                    redirect_stdout(io.StringIO()), redirect_stderr(warnings):
                plots.main(["--results", folder, "--out", folder, "--learning-curves"])
            self.assertIn("3 of 5", warnings.getvalue())
            report = json.loads((Path(folder) / "figure_provenance.json").read_text())
            self.assertEqual(report["parity_availability"], .75)
            self.assertEqual(len(report["parity_metrics"]), 6)
            self.assertEqual(len(report["figures"]), 2)
            points = pd.read_csv(next(Path(folder).glob("*_points.csv")), dtype=str, keep_default_na=False)
            self.assertEqual(set(points.Record_ID), {"01", "1", "NA"})
            self.assertNotIn("ET", set(points.family))

    def test_legacy_parity_without_coverage_counts(self):
        frame, _ = synthetic_tables()
        panel, _ = plots.select_parity(frame.drop(columns=["n_total", "n_heldout_predictions"]),
                                       "random", "Group2", "Vu_kN", .4)
        self.assertIn("3 specimens", plots.coverage_text(panel))

    def test_curve_requirements(self):
        _, summary = synthetic_tables()
        with self.assertRaisesRegex(ValueError, "at least two"):
            plots.learning_levels(summary[summary.availability == .4], "random", "Group2", "Vu_kN")
        with self.assertRaisesRegex(ValueError, "Missing or duplicate"):
            plots.learning_levels(summary.iloc[1:], "random", "Group2", "Vu_kN")
