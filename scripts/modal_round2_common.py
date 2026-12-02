"""Torch-free reservations and normal-image selection for the second research round."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from modal_head_common import fingerprint


def retry_failed_controller(explicit_resume, previous_status):
    """A sticky resume argument must not discard live children after preemption."""
    return bool(explicit_resume and previous_status and previous_status.get('status') == 'failed')


def load_category_result(folder: Path, key: str):
    """Reuse a completed category only after validating its inputs and output files."""
    from inspector.utils.hashing import hash_file

    marker = folder / 'category-complete.json'
    if not marker.exists():
        return None
    row = json.loads(marker.read_text())
    if row['key'] != key or not row['files']:
        raise ValueError('category checkpoint identity mismatch')
    for name, digest in row['files'].items():
        target = (folder / name).resolve()
        if not target.is_relative_to(folder.resolve()) or not target.is_file() or hash_file(target) != digest:
            raise ValueError('category checkpoint output checksum mismatch')
    return row


def save_category_result(folder: Path, key: str, rows: dict, audit: dict):
    from inspector.utils.hashing import hash_file

    marker = folder / 'category-complete.json'
    temporary = marker.with_suffix('.tmp')
    files = {p.relative_to(folder).as_posix(): hash_file(p) for p in folder.rglob('*')
             if p.is_file() and p not in (marker, temporary)}
    if not files:
        raise ValueError('cannot checkpoint an empty category')
    temporary.write_text(json.dumps({'key': key, 'rows': rows, 'audit': audit, 'files': files}, indent=2))
    temporary.replace(marker)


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


def axis_windows(length, size=16, overlap=4):
    """Fixed-size model contexts with disjoint central ownership of every token."""
    if length < 1 or size < 1 or not 0 <= overlap < size:
        raise ValueError('invalid tiled inference geometry')
    if length <= size:
        return [(0, length, 0, length)]
    count = math.ceil((length - size) / (size - overlap)) + 1
    starts = [round(i * (length - size) / (count - 1)) for i in range(count)]
    cuts = [0, *((starts[i - 1] + size + starts[i]) // 2 for i in range(1, count)), length]
    return [(start, start + size, cuts[i], cuts[i + 1]) for i, start in enumerate(starts)]


def frozen_baseline_paths(cat, expected):
    """Read an explicitly recorded M02 cache, including its historical worker hash."""
    from inspector.config import load_config
    from inspector.runner import implementation_id
    from inspector.utils.hashing import hash_object

    base = Path('/data/baseline') / cat
    manifest = json.loads((base / 'manifest.json').read_text())
    body = {k: v for k, v in manifest.items() if k != 'manifest_hash'}
    if hash_object(body) != manifest['manifest_hash']:
        raise ValueError('M02 manifest content changed')
    current = {'manifest_hash': manifest['manifest_hash'], 'implementation_id': implementation_id(),
               'worker_sha256': expected['worker_sha256'],
               'recipes': [load_config(p) for p in (
                   '/workspace/configs/data/mvtec_ad2.yaml',
                   '/workspace/configs/recipes/candidate-v5-component-dinov3hplus.yaml',
                   '/workspace/configs/recipes/candidate-v3-patchcore-1280.yaml')]}
    if current != expected:
        raise ValueError('M02 data, implementation or recipe identity changed')
    directory = Path('/results/baseline') / cat / hash_object(expected)[:16]
    scored = json.loads((directory / 'scored.json').read_text())
    if scored['identity'] != expected or scored['category'] != cat:
        raise ValueError('M02 frozen cache provenance mismatch')
    return base, manifest, expected, directory
