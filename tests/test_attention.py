"""Required independent PyTorch reference for incremental C++17 attention."""
import unittest
from scripts.attention_audit import run_audit


class AttentionParityTests(unittest.TestCase):
    def test_incremental_matches_full_causal_pytorch_math(self):
        report = run_audit()
        self.assertEqual(report["status"], "passed")
        self.assertEqual([(r["heads"], r["head_dim"], r["tokens"]) for r in report["fixtures"]],
                         [(1, 1, 1), (2, 8, 32), (3, 5, 17), (2, 8, 16)])
        self.assertTrue(all("torch.float64" in r for r in report["fixtures"]))
        self.assertEqual(sum("torch.float32" in r for r in report["fixtures"]), 3)
