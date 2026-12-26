"""Run even in an installation with only the Python standard library."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

from .class_data import DEFAULTS, checked, examples, metrics, order, predictions


class Classifier(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root/"training.examples.jsonl"
        self.rows = [dict(text=t, label=l, split=s) for t, l, s in [
            ("My card", "billing", "train"), ("reset", "account", "train"),
            ("pay now", "billing", "validation"), ("my key", "account", "test")]]

    def parse(self):
        self.path.write_text("".join(json.dumps(row)+"\n" for row in self.rows))
        return examples(self.path)

    def test_roles_and_identity(self):
        groups, names, original = self.parse()
        self.assertEqual(names, ["account", "billing"])
        self.assertEqual(groups["test"], [("my key", "account")])
        self.rows[0]["text"] += " failed"
        self.assertNotEqual(self.parse()[2], original)
        self.rows[0]["text"] = "MY\tｋey"
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.parse()

    def test_label_and_data_validation(self):
        for key, value in [("split", "val"), ("label", "x\n"), ("label", "unknown"),
                           ("label", "Billing"), ("text", " "), ("text", "🌠"*2049)]:
            original = self.rows[-1][key]
            self.rows[-1][key] = value
            with self.assertRaises(ValueError):
                self.parse()
            self.rows[-1][key] = original

    def test_settings(self):
        self.assertEqual(checked(DEFAULTS), DEFAULTS)
        for key, value in [("seed", True), ("rank", 0), ("rate", float("nan")),
                           ("layers", -1), ("context", 8192), ("batch", 0)]:
            with self.assertRaises(ValueError):
                checked({**DEFAULTS, key: value})
        self.assertEqual(order(75, 42, 3), order(75, 42, 3))
        self.assertNotEqual(order(75, 42, 2), order(75, 42, 3))
        self.assertEqual(sorted(order(75, 42, 3)), list(range(75)))

    def test_metrics_and_csv(self):
        info = metrics([0, 1], [[0, 0], [1, 0]], 2)
        self.assertEqual(info["correct"], 1)
        self.assertAlmostEqual(info["macroF1"], 1/3)
        self.assertAlmostEqual(info["loss"], (math.log(2)+math.log(1+math.e))/2)
        p = self.root/"predictions.csv"
        args = (p, ["=1", "hi"], ["+abc", "known"], [[0, 1], [4, -1]], [False, True], .4, "known")
        self.assertEqual(predictions(*args)["review"], 2)
        with p.open() as stream:
            rows = list(csv.reader(stream))
        self.assertEqual(rows[1][0], "'=1")
        self.assertEqual(rows[1][-1], "Review label")
        self.assertEqual(rows[2][1], "'+abc")
        self.assertEqual(rows[2][-1], "Input truncated")
        with self.assertRaises(FileExistsError):
            predictions(*args)
