import importlib.util
from copy import deepcopy
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    'modal_numeric_checks', Path(__file__).resolve().parents[1] / 'scripts/modal_numeric_checks.py')
assert SPEC is not None and SPEC.loader is not None
checks = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checks)


def datasets():
    current = {'layout': 'mvtec_ad2', 'category': 'rice',
               'split_listing': {'train': 'a', 'validation': 'b', 'test_public': 'c'}}
    reference = deepcopy(current)
    reference['split_listing'].update(test_private='unused-private', test_private_mixed='unused-mixed')
    return current, reference


def test_deliberate_private_omission_keeps_public_comparison_exact():
    current, reference = datasets()
    result = checks.compare_public_dataset(current, reference)
    assert result['operative_equal']
    assert len(result['private_listing_differences']) == 2


def test_changed_training_identity_is_never_ignored():
    current, reference = datasets()
    current['split_listing']['train'] = 'changed'
    assert not checks.compare_public_dataset(current, reference)['operative_equal']


def test_private_inputs_present_in_cloud_are_rejected():
    current, reference = datasets()
    current['split_listing']['test_private'] = 'unexpected-inputs'
    assert not checks.compare_public_dataset(current, reference)['operative_equal']
