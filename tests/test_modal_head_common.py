import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    'modal_head_common', Path(__file__).resolve().parents[1] / 'scripts/modal_head_common.py')
assert SPEC is not None and SPEC.loader is not None
common = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(common)


def test_both_folds_exclude_their_own_head_images_and_ignore_input_order():
    assignments = {'a': 0, 'b': 1, 'c': 0, 'd': 1}
    for fold in (0, 1):
        fit, held = common.partition(list(assignments), assignments, fold)
        assert not set(fit).intersection(held)
        assert set(fit).union(held) == set(assignments)
        assert common.partition(list(reversed(assignments)), assignments, fold) == (fit, held)
    with pytest.raises(ValueError, match='does not match'):
        common.partition(['a', 'b'], assignments, 0)


def test_synthetic_holdout_groups_all_variants_by_original_image():
    ids = [f'image-{i}' for i in range(20)]
    assert common.head_holdout(ids, 'fruit_jelly', .2) == common.head_holdout(ids[::-1] + ids, 'fruit_jelly', .2)
    assert len(common.head_holdout(ids, 'fruit_jelly', .2)) == 4
    for group in ('validation', 'test_public'):
        with pytest.raises(ValueError, match='optimizer inputs'):
            common.require_head_group(group)


def test_shard_checksum_rejects_corruption_and_different_keys(tmp_path):
    import numpy as np

    path = tmp_path / 'feature.npz'
    common.save_npz(path, {'layers': np.ones((4, 3, 3), dtype=np.float16)}, 'key-a')
    assert common.verified(path, 'key-a')
    with pytest.raises(ValueError, match='corrupt'):
        common.verified(path, 'key-b')
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='corrupt'):
        common.verified(path, 'key-a')
