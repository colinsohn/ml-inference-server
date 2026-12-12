"""Mandatory cross-runtime execution plus corrupted-result rejection."""
import copy
from pathlib import Path
import unittest

from scripts.cross_runtime_audit import metrics, run_audit


class TestCrossRuntime(unittest.TestCase):
    def test_truncated_nonfinite_and_invalid_probabilities_fail_closed(self):
        reference = [[0.1, 0.2, 0.3, 0.4]]
        bad = [[], [[0.1, 0.2]], [[float("nan"), 0.2, 0.3, 0.4]],
               [[float("inf"), 0, 0, 0]], [[-0.1, 0.2, 0.3, 0.6]], [[0.1, 0.1, 0.1, 0.1]]]
        for candidate in bad:
            with self.subTest(candidate=candidate), self.assertRaises(ValueError):
                metrics(candidate, reference, rows=1)
        self.assertEqual(metrics(copy.deepcopy(reference), reference, rows=1)["max_absolute_error"], 0)

    def test_required_thousand_sample_three_runtime_parity(self):
        root = Path(__file__).resolve().parents[1]
        report = run_audit(root / "build/cross_runtime_probe")
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["samples"], 1000)
        self.assertEqual(len(report["runtime_comparisons"]), 4)
        for name, result in report["runtime_comparisons"].items():
            self.assertLess(result["max_absolute_error"], 5e-6 if "int8" in name else 1e-6)
        self.assertEqual(report["providers"], ["CPUExecutionProvider"])
        self.assertLess(report["cpp_weight_approximation"]["max_absolute_error"], 0.02)
