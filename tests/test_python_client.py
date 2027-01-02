import json
import unittest
from unittest.mock import patch
from python.client import InferenceClient, InferenceError
from python.load_probe import run_load


class ClientTests(unittest.TestCase):
    def test_malformed_outputs_fail_closed(self):
        client = InferenceClient('http://127.0.0.1:1', 'model', 2)
        bad = [b'{', b'[]', b'{}', b'x'*65537]
        for p in ([float('nan'), 0], [1], [-1,2], [0.1,0.1], [True,False]):
            bad.append(json.dumps({'model':'model','probabilities':p}).encode())
        for body in bad:
            with self.subTest(body=body[:40]), patch('urllib.request.OpenerDirector.open') as op:
                op.return_value.__enter__.return_value.read.return_value = body
                with self.assertRaises(InferenceError) as error:
                    client.predict([1])
                self.assertEqual(error.exception.category, 'invalid_response')

    def test_bounds_and_load_accounting(self):
        for url in ('https://127.0.0.1', 'http://example.com', 'http://u:p@localhost'):
            with self.assertRaises(ValueError):
                InferenceClient(url, 'model', 2)
        client = InferenceClient('http://localhost', 'model', 2)
        for features in ([], [True], [float('nan')]):
            with self.assertRaises(ValueError):
                client.predict(features)
        with patch.object(client, 'predict', side_effect=InferenceError('http_error',503)) as call:
            report = run_load(client, [1], requests=7, concurrency=3)
        self.assertEqual(call.call_count, 7)
        self.assertEqual(report['outcomes'], {'503':7})
        self.assertEqual(report['sla_compliant_successes'], 0)
        self.assertEqual(report['goodput_requests_per_second'], 0)

    def test_slow_valid_response_is_not_sla_goodput(self):
        client = InferenceClient('http://localhost', 'model', 2)
        with patch.object(client, 'predict', return_value=[0.5,0.5]), \
             patch('python.load_probe.time.perf_counter', side_effect=[0,0,.201,.3]):
            report = run_load(client, [1], requests=1, concurrency=1, sla_ms=200)
        self.assertEqual(report['outcomes'], {'success':1})
        self.assertEqual(report['sla_compliant_successes'], 0)
        self.assertEqual(report['all_attempt_latency_ms']['p99'], 201)

    def test_batch_validation_and_item_goodput(self):
        client = InferenceClient('http://localhost', 'model', 2)
        for rows in ([], [[]], [[1],[1,2]], [[1]]*17):
            with self.assertRaises(ValueError):
                client.predict_batch(rows)
        payload = json.dumps({'model':'model','batch_rows':2,'output_dim':2,
                              'probabilities':[0.2,0.8,0.4,0.6]}).encode()
        with patch('urllib.request.OpenerDirector.open') as op:
            op.return_value.__enter__.return_value.read.return_value = payload
            self.assertEqual(client.predict_batch([[1],[2]]), [[0.2,0.8],[0.4,0.6]])
        with patch.object(client, 'predict_batch', return_value=[[0.5,0.5]]*4), \
             patch('python.load_probe.time.perf_counter', side_effect=[0,0,.01,.02]):
            report = run_load(client, [1], requests=1, concurrency=1, sla_ms=200, batch_rows=4)
        self.assertEqual(report['sla_compliant_items'],4)
        self.assertEqual(report['goodput_items_per_second'],200)

    def test_extreme_numbers_are_classified_and_not_sent(self):
        client = InferenceClient('http://localhost','model',2)
        with patch('urllib.request.OpenerDirector.open') as op:
            with self.assertRaises(ValueError):
                client.predict([10**400])
            op.assert_not_called()
            op.return_value.__enter__.return_value.read.return_value = json.dumps(
                {'model':'model','probabilities':[10**400,0]}).encode()
            with self.assertRaises(InferenceError) as error:
                client.predict([1])
            self.assertEqual(error.exception.category,'invalid_response')

    def test_output_dimension_requires_integer_metadata(self):
        client = InferenceClient('http://localhost','model',1)
        for dim in (True,1.0,'1'):
            with self.subTest(dim=dim), patch('urllib.request.OpenerDirector.open') as op:
                op.return_value.__enter__.return_value.read.return_value = json.dumps(
                    {'model':'model','output_dim':dim,'probabilities':[1]}).encode()
                with self.assertRaises(InferenceError):
                    client.predict([1])
