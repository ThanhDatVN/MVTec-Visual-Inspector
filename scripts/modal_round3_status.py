"""Small read-only status snapshots without walking feature/map directories."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from modal_baseline import results


def snapshot(path):
    # A controller may be replacing a JSON file during a read-only snapshot.
    for attempt in range(4):
        raw = b''.join(results.read_file(path))
        try:
            return raw, json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError):
            if attempt == 3:
                raise
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies', nargs='+')
    parser.add_argument('--result', action='store_true')
    args = parser.parse_args()
    for study in args.studies:
        root = Path('reports/studies/modal') / study
        launch = json.loads((root / 'launch.json').read_text())
        if os.environ.get('MVI_MODAL_ACCOUNT') != str(launch['payload']['contract']['account']):
            raise ValueError('wrong account')
        raw, row = snapshot(launch['remote_directory'] + '/status.json')
        (root / 'status.json').write_bytes(raw)
        print(json.dumps({'study': study, **row}), flush=True)
        if args.result and row['status'] == 'completed':
            raw, result = snapshot(launch['remote_directory'] + '/result.json')
            (root / 'result.json').write_bytes(raw)
            print(json.dumps({'study': study, 'primary_gate': result.get('primary_gate'), 'fusion_gate': result.get('fusion_gate')}), flush=True)


if __name__ == '__main__':
    main()
