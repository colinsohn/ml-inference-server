"""Synthetic summary fixtures test dominance and corruption rejection, not performance."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('pareto_benchmark', Path(__file__).resolve().parents[1] / 'scripts/pareto_benchmark.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def samples():
    return [{'batch':b,'threads':t,'precision':p,'repeat':r,'samples':30*t,
             'p50_us':1.0,'p95_us':2.0,'p99_us':3.0,'wall_seconds':1.0,
             'items_per_second':30*t*b,'max_approximation_error':0.001}
            for b in (1,8,32) for t in (1,2,4) for p in ('FP32','INT8_WEIGHT_ONLY') for r in (0,1)]


class ParetoTests(unittest.TestCase):
    def test_dominance_tradeoff_and_ties(self):
        points = [{'name':'low_latency','items_per_second':10,'p99_us':1},
                  {'name':'high_throughput','items_per_second':20,'p99_us':2},
                  {'name':'dominated','items_per_second':9,'p99_us':3},
                  {'name':'tie','items_per_second':10,'p99_us':1}]
        self.assertEqual({p['name'] for p in gate.frontier(points)}, {'low_latency','high_throughput','tie'})
        with self.assertRaises(ValueError):
            gate.frontier([{'items_per_second':float('nan'),'p99_us':1}])

    def test_complete_grid_and_repeated_sample_validation(self):
        self.assertEqual(len(gate.summarize(samples(),30,2)),18)
        for field,value in [('p99_us',float('nan')),('samples',False),('repeat',0),
                            ('p50_us',4),('precision','unknown'),('max_approximation_error',.03)]:
            data=samples()
            data[1][field]=value
            with self.subTest(field=field), self.assertRaises(ValueError):
                gate.summarize(data,30,2)
        with self.assertRaises(ValueError):
            gate.summarize(samples()[:-1],30,2)
