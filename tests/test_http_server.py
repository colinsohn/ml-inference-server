"""End-to-end loopback HTTP/1.1 inference server integration tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request

from python.export_model import export_artifacts

ROOT_DIR = Path(__file__).resolve().parent.parent
CLI_BIN = ROOT_DIR / "build" / "ml-infer-cli"


class TestHttpInferenceServer(unittest.TestCase):
    def _http_request(self, url: str, method: str = "GET", payload: bytes | None = None):
        req = urllib.request.Request(url, data=payload, method=method)
        if payload is not None:
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            try:
                return err.code, err.read().decode("utf-8")
            finally:
                err.close()

    def test_loopback_http_predict_healthz_metrics_and_error_guards(self) -> None:
        self.assertTrue(CLI_BIN.exists(), f"Expected compiled CLI binary at {CLI_BIN}")
        with tempfile.TemporaryDirectory() as tmp:
            art_dir = Path(tmp)
            golden = export_artifacts(art_dir, num_samples=16, seed=20261126)

            proc = subprocess.Popen(
                [
                    str(CLI_BIN),
                    "serve",
                    str(art_dir / "fraud_scorer_v1.bin"),
                    "fraud_scorer",
                    "0",  # ephemeral loopback port
                    "4",  # worker threads
                    "64",  # max queue depth
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                assert proc.stdout is not None
                banner = proc.stdout.readline().strip()
                self.assertTrue(banner.startswith("LISTENING 127.0.0.1:"), f"Unexpected banner: {banner}")
                port = int(banner.split(":")[-1])
                base_url = f"http://127.0.0.1:{port}"

                # 1. GET /healthz
                status, body = self._http_request(f"{base_url}/healthz")
                self.assertEqual(status, 200)
                health = json.loads(body)
                self.assertEqual(health["status"], "ok")
                self.assertIn("fraud_scorer", health["models"])
                self.assertTrue(health["simd_backend"])

                # 2. POST /v1/models/fraud_scorer:predict matches PyTorch golden probabilities (< 1e-6)
                inputs_bytes = (art_dir / "golden_inputs.bin").read_bytes()
                import struct

                rows, cols = struct.unpack("<II", inputs_bytes[:8])
                flat_floats = struct.unpack(f"<{rows * cols}f", inputs_bytes[8:])
                sample0 = list(flat_floats[:cols])

                status, body = self._http_request(
                    f"{base_url}/v1/models/fraud_scorer:predict",
                    method="POST",
                    payload=json.dumps({"features": sample0, "timeout_ms": 200}).encode("utf-8"),
                )
                self.assertEqual(status, 200)
                pred = json.loads(body)
                self.assertEqual(pred["model"], "fraud_scorer")
                max_diff = max(
                    abs(float(a) - float(b))
                    for a, b in zip(pred["probabilities"], golden["expected_outputs"][0])
                )
                self.assertLess(max_diff, 1e-6)

                # Real C++ server path for dependency-free SDK and bounded closed-loop probe.
                from python.client import InferenceClient, InferenceError
                from python.load_probe import run_load
                client = InferenceClient(base_url, "fraud_scorer", len(golden["expected_outputs"][0]))
                self.assertLess(max(abs(a-b) for a,b in zip(client.predict(sample0),
                                golden["expected_outputs"][0])), 1e-6)
                probe = run_load(client, sample0, requests=12, concurrency=3, sla_ms=1000)
                self.assertEqual(probe["outcomes"], {"success": 12})
                with self.assertRaises(InferenceError) as missing:
                    InferenceClient(base_url, "unknown", 2).predict(sample0)
                self.assertEqual(missing.exception.status, 404)

                batch_inputs = [list(flat_floats[i*cols:(i+1)*cols]) for i in range(4)]
                batch_output = client.predict_batch(batch_inputs)
                for i, row in enumerate(batch_output):
                    self.assertLess(max(abs(a-b) for a,b in zip(row, golden["expected_outputs"][i])), 1e-6)
                for count in ("0", "17", "999", "x", "1.5"):
                    status, _ = self._http_request(f"{base_url}/v1/models/fraud_scorer:predict-batch/{count}",
                        method="POST", payload=json.dumps({"features":sample0}).encode())
                    self.assertEqual(status,400)
                with self.assertRaises(InferenceError) as malformed:
                    client.predict_batch([[1],[2]])
                self.assertEqual(malformed.exception.status,400)

                for budget in (-1, 1e308, "invalid"):
                    status, _ = self._http_request(f"{base_url}/v1/models/fraud_scorer:predict-batch/1",
                        method="POST", payload=json.dumps({"features":sample0,"timeout_ms":budget}).encode())
                    self.assertEqual(status,400)

                # 3. 16 concurrent HTTP prediction requests
                def call_sample(idx: int) -> int:
                    vec = list(flat_floats[idx * cols : (idx + 1) * cols])
                    st, resp_txt = self._http_request(
                        f"{base_url}/v1/models/fraud_scorer:predict",
                        method="POST",
                        payload=json.dumps({"features": vec, "timeout_ms": 500}).encode("utf-8"),
                    )
                    if st == 200:
                        parsed = json.loads(resp_txt)
                        diff = max(
                            abs(float(a) - float(b))
                            for a, b in zip(parsed["probabilities"], golden["expected_outputs"][idx])
                        )
                        assert diff < 1e-6, f"sample {idx} diff {diff}"
                    return st

                with ThreadPoolExecutor(max_workers=4) as ex:
                    statuses = list(ex.map(call_sample, range(16)))
                self.assertEqual(statuses, [200] * 16)

                # 4. Error handling: 404 unknown model, 400 wrong dimension, 400 malformed JSON, 504 zero timeout
                st404, _ = self._http_request(
                    f"{base_url}/v1/models/unknown:predict",
                    method="POST",
                    payload=json.dumps({"features": sample0}).encode("utf-8"),
                )
                self.assertEqual(st404, 404)

                st400_dim, _ = self._http_request(
                    f"{base_url}/v1/models/fraud_scorer:predict",
                    method="POST",
                    payload=json.dumps({"features": [1.0, 2.0]}).encode("utf-8"),
                )
                self.assertEqual(st400_dim, 400)

                st400_json, _ = self._http_request(
                    f"{base_url}/v1/models/fraud_scorer:predict",
                    method="POST",
                    payload=b"{broken_json",
                )
                self.assertEqual(st400_json, 400)

                st504, _ = self._http_request(
                    f"{base_url}/v1/models/fraud_scorer:predict",
                    method="POST",
                    payload=json.dumps({"features": sample0, "timeout_ms": 0}).encode("utf-8"),
                )
                self.assertEqual(st504, 504)

                # 5. GET /metrics Prometheus exposition verification
                st_m, metrics_txt = self._http_request(f"{base_url}/metrics")
                self.assertEqual(st_m, 200)
                self.assertIn("ml_infer_requests_completed_total 31", metrics_txt)
                self.assertIn("ml_infer_requests_shed_deadline_total 1", metrics_txt)
                self.assertIn("ml_infer_arena_heap_reallocations_total 0", metrics_txt)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()
                if proc.stderr is not None:
                    proc.stderr.close()


if __name__ == "__main__":
    unittest.main()
