"""Execute the committed pure-Python notebook cells, without requiring Jupyter."""
import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ['ORT_DISABLE_TELEMETRY'] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    raw = (ROOT / 'notebooks/synthetic_export_quantization.ipynb').read_bytes()
    notebook = json.loads(raw)
    if notebook['nbformat'] != 4:
        raise ValueError('unsupported notebook format')
    namespace = {'__name__':'__main__'}
    try:
        for index, cell in enumerate(notebook['cells']):
            if cell['cell_type'] == 'code':
                if cell['outputs'] or cell['execution_count'] is not None:
                    raise ValueError('notebook must not commit execution artifacts')
                exec(compile(''.join(cell['source']), f'notebook-cell-{index}', 'exec'), namespace)
        report = namespace['report']
        if report['status'] != 'passed':
            raise RuntimeError('notebook did not pass')
        report['notebook_sha256'] = hashlib.sha256(raw).hexdigest()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2)+'\n')
    finally:
        if 'workspace' in namespace:
            namespace['workspace'].cleanup()


if __name__ == '__main__':
    main()
