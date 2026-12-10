"""Explicit metadata-only cache-marker repair and budget-preserving query recovery."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import modal
import modal_native_normal_pilot as original
from modal_baseline import results, write_json

app = original.app
ROOT = Path('reports/studies/modal/native-normal-models')


def repair():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    launch = json.loads((ROOT / 'query-launch.json').read_text())
    payload = launch['payload']
    checks = {}
    uploads = {}
    for cat, receipt in payload['fit_result']['categories'].items():
        base = payload['fit']['remote_directory'] + '/' + cat
        raw = b''.join(results.read_file(base + '/fit.json'))
        if json.loads(raw) != receipt:
            raise ValueError('original fit summary differs from registered receipt')
        digest = hashlib.sha256()
        for chunk in results.read_file(base + '/fit.npz'):
            digest.update(chunk)
        if digest.hexdigest() != receipt['fit_sha256']:
            raise ValueError('fitted binary differs; metadata repair forbidden')
        marker = {'cache_key': receipt['fit_key'], 'sha256': receipt['fit_sha256']}
        uploads[base + '/fit-receipt.json'] = raw
        uploads[base + '/fit.json'] = json.dumps(marker).encode()
        checks[cat] = {'original_receipt_matches': True, 'fit_sha256': digest.hexdigest(),
                       'restored_marker': marker}
    with results.batch_upload(force=True) as upload:
        for path, raw in uploads.items():
            upload.put_file(io.BytesIO(raw), path)
    for path, raw in uploads.items():
        if b''.join(results.read_file(path)) != raw:
            raise ValueError('metadata repair did not persist')
    write_json(ROOT / 'marker-repair.json', {'revision': 'restore-fit-cache-markers-v1',
               'checks': checks, 'readback_verified': True, 'numeric_changes': False,
               'refitting': False, 'old_query_call_id': launch['call_id']})
    print(json.dumps({'repair_verified': True, 'numeric_changes': False}))


@app.local_entrypoint()
def recover():
    if os.environ.get('MVI_MODAL_ACCOUNT') != '3':
        raise ValueError('use account 3')
    launch = json.loads((ROOT / 'query-launch.json').read_text())
    if 'recovery' in launch:
        raise ValueError('recovery already launched; inspect recorded call')
    proof = json.loads((ROOT / 'marker-repair.json').read_text())
    if not proof['readback_verified'] or proof['old_query_call_id'] != launch['call_id']:
        raise ValueError('matching metadata repair proof required')
    status = modal.FunctionCall.from_id(launch['call_id']).get(timeout=0)
    if status['status'] != 'failed':
        raise ValueError('only the explicitly failed root may be recovered')
    for name, digest in launch['payload']['sources'].items():
        if hashlib.sha256((Path('scripts') / name).read_bytes()).hexdigest() != digest:
            raise ValueError('registered numerical worker changed')
    ledger = [json.loads(line) for line in b''.join(results.read_file(launch['remote_directory'] + '/ledger.jsonl')).decode().splitlines()]
    held = sum(r['reserved_usd'] for r in ledger)
    cap = launch['payload']['contract']['budget_usd']
    if held + launch['planned_reservations_usd'] > cap:
        raise ValueError('failed reservations plus resumed worst-case calls exceed original cap')
    write_json(ROOT / 'query-launch-history' / (launch['call_id'] + '.json'), launch)
    write_json(ROOT / 'failed-query-status.json', status)
    call = original.pipeline.spawn(launch['payload'], '/results' + launch['remote_directory'], launch['rates'])
    launch.update(call_id=call.object_id, recovery={'revision': proof['revision'], 'prior_call_id': proof['old_query_call_id'],
                  'prior_held_reservations_usd': held, 'total_worst_case_usd': held + launch['planned_reservations_usd'],
                  'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    write_json(ROOT / 'query-launch.json', launch)
    print(json.dumps({'call_id': call.object_id, 'total_worst_case_usd': held + launch['planned_reservations_usd'], 'cap_usd': cap}))


if __name__ == '__main__':
    repair()
