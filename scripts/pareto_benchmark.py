"""Reproducible C++20 fixed-batch caller-thread/precision sweep; no serving claim."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def frontier(points):
    for point in points:
        if any(type(point[k]) not in (int,float) or not math.isfinite(point[k]) or point[k] <= 0
               for k in ('items_per_second','p99_us')):
            raise ValueError('invalid frontier point')
    return [p for p in points if not any(
        q['items_per_second'] >= p['items_per_second'] and q['p99_us'] <= p['p99_us']
        and (q['items_per_second'] > p['items_per_second'] or q['p99_us'] < p['p99_us'])
        for q in points)]


def summarize(runs, iterations, repeats):
    expected = {(b,t,p) for b in (1,8,32) for t in (1,2,4) for p in ('FP32','INT8_WEIGHT_ONLY')}
    groups = {key:[] for key in expected}
    if len(runs) != len(expected)*repeats:
        raise ValueError('incomplete sweep')
    for run in runs:
        if any(type(run[k]) is not int for k in ('batch','threads','samples')):
            raise ValueError('invalid configuration/count type')
        key = (run['batch'],run['threads'],run['precision'])
        if key not in groups or type(run['repeat']) is not int or not 0 <= run['repeat'] < repeats:
            raise ValueError('undeclared configuration/repeat')
        if run['samples'] != iterations*run['threads']:
            raise ValueError('sample count mismatch')
        for name in ('p50_us','p95_us','p99_us','wall_seconds','items_per_second','max_approximation_error'):
            if type(run[name]) not in (int,float) or not math.isfinite(run[name]) or run[name] < 0:
                raise ValueError('invalid numerical result')
        if not (0 < run['p50_us'] <= run['p95_us'] <= run['p99_us'] and run['wall_seconds']>0
                and run['items_per_second']>0 and run['max_approximation_error']<.02):
            raise ValueError('invalid latency/error bounds')
        groups[key].append(run)
    points=[]
    for (batch,threads,precision), samples in sorted(groups.items()):
        if {s['repeat'] for s in samples} != set(range(repeats)) or len(samples)!=repeats:
            raise ValueError('duplicate/missing repeat')
        points.append({'batch':batch,'threads':threads,'precision':precision,
                       'p99_us':statistics.median(s['p99_us'] for s in samples),
                       'items_per_second':statistics.median(s['items_per_second'] for s in samples)})
    return points


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--iterations',type=int,default=300)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if not 30 <= args.iterations <= 5000 or not 1 <= args.repeats <= 5:
        raise ValueError('invalid bounded sweep')
    binary=ROOT/'build/pareto_probe'
    binary.parent.mkdir(exist_ok=True)
    compiler=shutil.which('clang++') or shutil.which('g++')
    source_paths=[ROOT/'src/inference_engine.cpp',ROOT/'include/inference_engine.hpp',ROOT/'tests/pareto_probe.cpp']
    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    subprocess.run([compiler,'-std=c++20','-O3','-Wall','-Wextra','-Werror','-pthread','-I',str(ROOT/'include'),
                    str(ROOT/'src/inference_engine.cpp'),str(ROOT/'tests/pareto_probe.cpp'),'-o',str(binary)],check=True)
    raw=json.loads(subprocess.check_output([str(binary),str(args.iterations),str(args.repeats)],text=True,timeout=180))
    if source_hashes != {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}:
        raise RuntimeError('source changed during benchmark')
    points=summarize(raw['runs'],args.iterations,args.repeats)
    report={'source_sha256':source_hashes,'schema_version':1,'model_seed':20261224,'model_dims':[16,64,32,4],
            'iterations_per_thread':args.iterations,'repeats':args.repeats,'warmups_per_thread':20,
            'environment':{'compiler':raw['compiler'],'system':platform.system(),'machine':platform.machine(),
                           'flags':'-std=c++20 -O3 -Wall -Wextra -Werror -pthread'},
            'runs':raw['runs'],'median_points':points,'pareto_frontier':frontier(points),
            'scope':'Synthetic untrained C++20 GELU/layernorm/softmax MLP. INT8 weights with FP32 '
                    'activations/accumulation, both caches resident. Threads are independent callers, '
                    'not intra-operator threads. Fixed ready batches exclude queue formation and HTTP. '
                    'Per-call latency includes allocation/math; wall includes validation, barrier and joins '
                    'but excludes thread creation and warmups. Rotated/reversed order, one host, finite samples. '
                    'No production capacity, statistical significance, HTTP batching-policy or real accuracy claim.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
