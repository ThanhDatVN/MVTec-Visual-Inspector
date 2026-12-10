"""Release unused completed-call reservations; keep original ledger entries as evidence.

This is budget accounting, not an invoice. Failed or unfinished calls retain their envelope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def completion_path(entry: dict, root: Path) -> Path | None:
    action, cat = entry['action'], entry['category']
    if entry.get('event') or cat == 'controller':
        return None
    if action.startswith('diagnostic-'):
        return root / 'diagnostic' / f"{cat}-{action.removeprefix('diagnostic-')}.json"
    if action in ('prepare', 'score', 'evaluate'):
        return root / 'baseline' / f'{cat}-{action}.json'
    return None


def merge_ledger(path: Path, incoming: bytes) -> None:
    """Collecting an older controller must never erase later reservations or settlements."""
    existing = path.read_text().splitlines() if path.exists() else []
    entries, seen = [], {}
    for line in [*existing, *incoming.decode('utf-8').splitlines()]:
        entry = json.loads(line)
        key = ('settlement', entry['reservation_sha256']) if entry.get('event') else ('reservation', digest(entry))
        if key in seen:
            if entry.get('event') and any(entry[k] != seen[key][k]
                                          for k in ('reserved_usd', 'settled_budget_usd', 'completion_sha256')):
                raise ValueError('conflicting reservation settlements')
            continue
        seen[key] = entry
        entries.append(entry)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(e) + '\n' for e in entries), encoding='utf-8')
    temporary.replace(path)


def reconcile(ledger: Path, root: Path, *, apply: bool = False) -> dict:
    history = [json.loads(line) for line in ledger.read_text().splitlines()]
    originals = {digest(e): e for e in history if not e.get('event')}
    released = set()
    for event in (e for e in history if e.get('event')):
        key = event['reservation_sha256']
        if (event['event'] != 'release_unused_reservation' or key not in originals or key in released
                or not -originals[key]['reserved_usd'] <= event['reserved_usd'] <= 0):
            raise ValueError('invalid or duplicated budget settlement')
        path = root / event['completion_file']
        raw = path.read_bytes()
        normalized = raw.replace(b'\r\n', b'\n')
        # Git may translate tracked JSON between LF and CRLF; numeric contents stay pinned.
        allowed = {hashlib.sha256(data).hexdigest()
                   for data in (raw, normalized, normalized.replace(b'\n', b'\r\n'))}
        if event['completion_sha256'] not in allowed:
            raise ValueError('settled completion record changed')
        released.add(key)
    events = []
    for key, entry in originals.items():
        if key in released:
            continue
        path = completion_path(entry, root)
        if path is None or not path.is_file():
            continue
        raw = path.read_bytes()
        record = json.loads(raw)
        if record.get('status') not in ('completed', 'scored', 'prepared') or record.get('category') != entry['category']:
            continue
        seconds = float(record['seconds'])
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError('invalid completion duration')
        # Retain the original 30-second startup/idle margin; release only unused timeout.
        settled = min(entry['reserved_usd'], (seconds + 30) * entry['hourly_usd'] / 3600)
        amount = entry['reserved_usd'] - settled
        if amount <= 1e-12:
            continue
        events.append({'event': 'release_unused_reservation', 'reservation_sha256': key,
                       'account': entry['account'], 'category': entry['category'],
                       'action': entry['action'] + '-settlement', 'reserved_usd': -amount,
                       'settled_budget_usd': settled, 'hourly_usd': 0., 'started_utc': time.time(),
                       'completion_file': path.relative_to(root).as_posix(),
                       'completion_sha256': hashlib.sha256(raw).hexdigest()})
    before = sum(e['reserved_usd'] for e in history)
    if apply and events:
        with ledger.open('a', encoding='utf-8') as stream:
            for event in events:
                stream.write(json.dumps(event) + '\n')
    return {'applied': apply, 'completed_reservations_released': len(events),
            'budget_before_usd': before, 'released_usd': -sum(e['reserved_usd'] for e in events),
            'budget_after_usd': before + sum(e['reserved_usd'] for e in events),
            'policy': 'completed recorded duration plus original 30-second margin; unknown calls retain full reservation'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path('reports/studies/modal')
    result = reconcile(Path('artifacts/modal/baseline/ledger.jsonl'), root, apply=args.apply)
    if args.apply:
        (root / 'budget-reconciliation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        history = [json.loads(line) for line in Path('artifacts/modal/baseline/ledger.jsonl').read_text().splitlines()]
        (root / 'baseline-ledger.json').write_text(json.dumps({'entries': history}, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
