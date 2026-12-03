"""Small read-only status snapshots without walking feature/map directories."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from modal_baseline import results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('studies', nargs='+')
    args = parser.parse_args()
    for study in args.studies:
        root = Path('reports/studies/modal') / study
        launch = json.loads((root / 'launch.json').read_text())
        if os.environ.get('MVI_MODAL_ACCOUNT') != str(launch['payload']['contract']['account']):
            raise ValueError('wrong account')
        raw = b''.join(results.read_file(launch['remote_directory'] + '/status.json'))
        row = json.loads(raw)
        (root / 'status.json').write_bytes(raw)
        print(json.dumps({'study': study, **row}), flush=True)


if __name__ == '__main__':
    main()
