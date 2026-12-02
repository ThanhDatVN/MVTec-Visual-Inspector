"""Torch-free reservations and normal-image selection for the second research round."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from modal_head_common import fingerprint


def normal_selection(ids, category, seed, count):
    if len(ids) != len(set(ids)) or count < 2 or count > len(ids):
        raise ValueError('invalid normal-training subset')
    return sorted(ids, key=lambda identity: fingerprint({'category': category, 'seed': seed, 'id': identity}))[:count]


def reserve_call(path: Path, *, account, action, hourly, seconds, cap):
    if account not in (1, 2, 3, 4, 5) or not all(math.isfinite(v) and v >= 0 for v in (hourly, seconds, cap)):
        raise ValueError('invalid explicit-account budget reservation')
    history = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    if any(row['account'] != account for row in history):
        raise ValueError('mixed-account ledger')
    amount = hourly * (seconds + 30) / 3600
    if sum(row['reserved_usd'] for row in history) + amount > cap:
        raise ValueError('bounded pilot budget exhausted; no compute launched')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'account': account, 'action': action, 'hourly_usd': hourly,
                                'reserved_usd': amount, 'started_utc': time.time()}) + '\n')
