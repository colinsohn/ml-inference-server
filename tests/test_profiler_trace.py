"""Parse real C++ trace output; validate Chrome units against integer ns records."""
import json
from pathlib import Path
import subprocess
import unittest


class ProfilerTraceTest(unittest.TestCase):
    def test_trace_schema_and_nanosecond_conversion(self):
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run([str(root / "build/test_profiler"), "--trace"],
                                check=True, capture_output=True, text=True, timeout=10)
        payload = json.loads(result.stdout)
        trace = payload["trace"]
        self.assertEqual(trace["dropped_events"], 0)
        self.assertEqual(trace["displayTimeUnit"], "ns")
        self.assertEqual(len(trace["traceEvents"]), 8)
        for event, (start, duration) in zip(trace["traceEvents"], payload["events_ns"]):
            self.assertEqual(event["ph"], "X")
            self.assertEqual(event["tid"], 7)
            self.assertTrue(event["args"]["completed"])
            self.assertAlmostEqual(event["ts"] * 1000, start, places=5)
            self.assertAlmostEqual(event["dur"] * 1000, duration, places=5)
