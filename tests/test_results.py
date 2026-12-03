"""Checks for the saved Milestone 5 results and result regeneration."""

import csv
import math
from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
RAW_RESULTS = ROOT / "outputs" / "m5_raw_per_seed.csv"
MAIN_RESULTS = ROOT / "outputs" / "m5_main_results.csv"
MANIFEST = ROOT / "outputs" / "geographic_manifest_rebuilt.csv"
REGEN_SCRIPT = ROOT / "src" / "reproduce_results.py"
REGEN_DIR = ROOT / "outputs" / "reproduced"

EXPECTED_MODELS = {
    "Majority-Class Baseline",
    "PCA + Random Forest",
    "ResNet-18 (Proposed)",
}
EXPECTED_SEEDS = {42, 100, 2026, 777, 999}
METRIC_COLUMNS = ("val_acc", "val_f1", "ood_acc", "ood_f1")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def historical_values(text):
    """Extract mean, SD, and CI bounds from the formatted historical cell."""
    values = re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", text)
    if len(values) != 4:
        raise ValueError(f"Could not parse historical summary: {text!r}")
    return tuple(float(value) for value in values)


class Milestone5ResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_rows = read_csv(RAW_RESULTS)
        cls.main_rows = {row["model"]: row for row in read_csv(MAIN_RESULTS)}
        cls.manifest_rows = read_csv(MANIFEST)

    def test_expected_models_and_five_runs_per_model(self):
        models = {row["model"] for row in self.raw_rows}
        self.assertEqual(models, EXPECTED_MODELS)
        for model in EXPECTED_MODELS:
            model_rows = [row for row in self.raw_rows if row["model"] == model]
            self.assertEqual(len(model_rows), 5)
            self.assertEqual({int(row["seed"]) for row in model_rows}, EXPECTED_SEEDS)

    def test_no_duplicate_model_seed_pairs(self):
        pairs = [(row["model"], int(row["seed"])) for row in self.raw_rows]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_metrics_are_finite_and_between_zero_and_one(self):
        for row in self.raw_rows:
            for column in METRIC_COLUMNS:
                value = float(row[column])
                self.assertTrue(math.isfinite(value), f"Invalid {column}: {value}")
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_raw_averages_match_historical_aggregate_table(self):
        aggregate_columns = {
            "val_acc": "val_acc",
            "val_f1": "val_macro_f1",
            "ood_acc": "ood_acc",
            "ood_f1": "ood_macro_f1",
        }
        for model in EXPECTED_MODELS:
            model_rows = [row for row in self.raw_rows if row["model"] == model]
            for metric, aggregate_column in aggregate_columns.items():
                values = [float(row[metric]) for row in model_rows]
                mean = sum(values) / len(values)
                sd = math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
                margin = 2.7764451051977987 * sd / math.sqrt(len(values))
                expected = (mean, sd, mean - margin, mean + margin)
                actual = historical_values(self.main_rows[model][aggregate_column])
                for observed, saved in zip(expected, actual):
                    self.assertAlmostEqual(observed, saved, delta=0.000051)

    def test_manifest_counts_unique_ids_and_geographic_separation(self):
        ids = [row["sample_id"] for row in self.manifest_rows]
        self.assertTrue(all(ids))
        self.assertEqual(len(ids), len(set(ids)))
        development = [row for row in self.manifest_rows if row["candidate_partition"] == "development"]
        ood = [row for row in self.manifest_rows if row["candidate_partition"] == "ood_test"]
        self.assertEqual(len(development), 17580)
        self.assertEqual(len(ood), 6231)
        dev_countries = {row["country_code"] for row in development}
        ood_countries = {row["country_code"] for row in ood}
        self.assertTrue(all(dev_countries))
        self.assertTrue(all(ood_countries))
        self.assertTrue(dev_countries.isdisjoint(ood_countries))

    def test_regeneration_script_creates_expected_files(self):
        result = subprocess.run(
            [sys.executable, str(REGEN_SCRIPT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((REGEN_DIR / "main_results.csv").is_file())
        self.assertTrue((REGEN_DIR / "model_comparison_ci.png").is_file())


if __name__ == "__main__":
    unittest.main()
