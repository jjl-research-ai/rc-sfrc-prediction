"""Check workflow entry points and source safeguards without model fitting."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import train
from rc_sfrc.preprocessing import BASE, sha


class WorkflowChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.output = self.root / "run"

    def run_command(self, *args):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            train.main(list(args) + ["--out", str(self.output)])
        return text.getvalue()

    def test_check_writes_nothing_and_never_fits(self):
        with patch.object(train.rc, "run_training", side_effect=AssertionError), \
                patch.object(train, "deploy", side_effect=AssertionError), \
                patch.object(train, "source_model", side_effect=AssertionError):
            report = self.run_command("--demo", "--evaluate", "--repeats", "2", "--split-mode", "both")
            self.assertIn("4 outer split/share settings", report)
            self.assertIn("Validation passed", report)
            self.assertFalse(self.output.exists())

    def test_copied_inputs_rejected(self):
        path = train.HERE / "examples/SFRC_example.csv"
        copy = self.root / "rc.csv"
        copy.write_bytes(path.read_bytes())
        with self.assertRaisesRegex(ValueError, "separate RC"):
            self.run_command("--rc", str(copy), "--sfrc", str(path))

    def test_existing_run_protected(self):
        self.output.mkdir()
        keep = self.output / "keep.txt"
        keep.write_text("original")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_command("--demo", "--fit")
        self.assertEqual(keep.read_text(), "original")

    def test_full_schedule(self):
        cfg = train.settings(train.parse_args(["--full-study"]))
        self.assertEqual(cfg["repeats"], 25)
        self.assertEqual(cfg["split_modes"], ["random", "study"])
        self.assertEqual(cfg["availabilities"], [i/10 for i in range(1, 11)])
        self.assertEqual(cfg["families"], ["XGB", "RF", "GBT", "ET"])

    def test_source_only_selection_and_hash_checks(self):
        (self.root / "models").mkdir()
        (self.root / "input").mkdir()
        lockfile = self.root / "input/source_lock.json"
        models = {}
        for t in train.rc.TARGETS:
            model = self.root / f"models/RC_locked_{t}.joblib"
            model.write_bytes(b"synthetic placeholder")
            models[t] = sha(model)
        lock = dict(state="LOCKED", features=BASE, models=models,
                    selected_families={t: "RF" for t in models},
                    selection_rule={"primary_metric": "mean_fold_CEI"},
                    SFRC_labels_used_for_selection=False)
        args = ["--source-run", str(self.root), "--sfrc", str(train.HERE / "examples/SFRC_example.csv")]
        lockfile.write_text(json.dumps(lock))
        self.assertIn("Validation passed", self.run_command(*args))
        for change in (dict(selection_rule={"primary_metric": "R2"}),
                       dict(SFRC_labels_used_for_selection=True),
                       dict(selected_families={t: "unregistered" for t in models})):
            lockfile.write_text(json.dumps(lock | change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_command(*args)
        lockfile.write_text(json.dumps(lock))
        model.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "mismatched"):
            self.run_command(*args)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
