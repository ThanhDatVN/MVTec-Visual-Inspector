"""Torch-free identities and isolation checks shared by the matched head pilot."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def partition(ids: list[str], assignments: dict[str, int], fold: int) -> tuple[list[str], list[str]]:
    if fold not in (0, 1) or set(ids) != set(assignments) or len(ids) != len(set(ids)):
        raise ValueError('training fold manifest does not match the actual normal images')
    if set(assignments.values()) != {0, 1}:
        raise ValueError('exactly two nonempty train-head folds are required')
    fit = sorted(i for i in ids if assignments[i] != fold)
    held = sorted(i for i in ids if assignments[i] == fold)
    if not fit or not held or set(fit).intersection(held):
        raise ValueError('self-inclusion in the head feature bank')
    return fit, held


def head_holdout(ids: list[str], category: str, fraction: float) -> set[str]:
    unique = sorted(set(ids), key=lambda i: fingerprint({'version': 1, 'category': category, 'image': i}))
    count = max(1, min(len(unique) - 1, round(len(unique) * fraction)))
    return set(unique[:count])


def require_head_group(group: str) -> None:
    if group not in ('head', 'synthetic'):
        raise ValueError('optimizer inputs must come from held-out training normals or their synthetic variants')


def save_npz(path: Path, arrays: dict, key: str) -> None:
    import numpy as np

    from inspector.utils.hashing import hash_file

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    marker = path.with_suffix('.json')
    temporary = marker.with_suffix('.partial')
    temporary.write_text(json.dumps({'cache_key': key, 'sha256': hash_file(path)}))
    temporary.replace(marker)


def verified(path: Path, key: str) -> bool:
    from inspector.utils.hashing import hash_file

    marker = path.with_suffix('.json')
    if not marker.exists():
        return False
    info = json.loads(marker.read_text())
    if info['cache_key'] != key or not path.is_file() or info['sha256'] != hash_file(path):
        raise ValueError('incompatible or corrupt head feature shard')
    return True
