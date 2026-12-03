"""Read-only, bounded progress watcher; does not spawn Modal workers."""

from __future__ import annotations

import json
import os
import time
from contextlib import suppress
from pathlib import Path

from modal_baseline import results


def main():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use the account-3 environment launcher')
    launch = json.loads(Path('reports/studies/modal/vector-residual-fit/launch.json').read_text())
    remote = launch['remote_directory']
    target = Path('artifacts/modal/vector-residual-fit/live-status.json')
    previous = None
    for _ in range(160):
        try:
            state = json.loads(b''.join(results.read_file(remote + '/status.json')))
        except json.JSONDecodeError:
            time.sleep(5)
            continue
        current = state.get('phase', '').removesuffix('-train')
        if current in launch['payload']['contract']['categories']:
            with suppress(FileNotFoundError, json.JSONDecodeError):
                state['training'] = json.loads(b''.join(results.read_file(remote + '/' + current + '/training-progress.json')))
        serialized = json.dumps(state)
        if serialized != previous:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(serialized, encoding='utf-8')
            training = state.get('training', {})
            print(json.dumps({'status': state['status'], 'phase': state.get('phase'),
                              'step': training.get('step'), 'latest_curve': training.get('curves', [None])[-1],
                              'error': state.get('error')}), flush=True)
            previous = serialized
        if state['status'] in ('completed', 'failed'):
            break
        time.sleep(45)


if __name__ == '__main__':
    main()
