import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_component_mask_core import decision, normal_gate


def fixture():
    cfg = json.loads(Path('configs/experiments/modal/component-preserving-mask-screen-v1.json').read_text())
    row = {'images': 10, 'pixels': 1000000, 'control_fp_pixels': 0, 'candidate_fp_pixels': 1,
           'image_decisions_identical': True, 'control_mask_subset_of_candidate': True}
    return cfg, {c: copy.deepcopy(row) for c in cfg['categories']}


def test_any_category_normal_regression_stops_the_global_public_screen():
    cfg, rows = fixture()
    assert normal_gate(rows, cfg)['passed']
    rows['can']['candidate_fp_pixels'] = 11
    assert not normal_gate(rows, cfg)['passed']


def test_missing_categories_and_changed_image_decisions_cannot_pass():
    cfg, rows = fixture()
    rows['rice']['image_decisions_identical'] = False
    assert not normal_gate(rows, cfg)['passed']
    del rows['rice']
    with pytest.raises(ValueError, match='all registered'):
        normal_gate(rows, cfg)


def result_fixture():
    cfg, _ = fixture()
    row = {'rows': {arm: {'all': {'segf1': seg, 'classf1': .8, 'aupro_005': .7}}
                    for arm, seg in (('control', .6), ('candidate', .64))},
           'audit': {'image_decisions_identical': True, 'maps_byte_identical': True, 'control_counts_exact': True}}
    return cfg, {'categories': {c: copy.deepcopy(row) for c in cfg['categories']},
                 'normal_gate': {'passed': True}, 'bootstrap': {'macro_segf1_delta_ci95': [.01, .08]}}


def test_positive_macro_does_not_override_a_category_regression():
    cfg, result = result_fixture()
    assert decision(result, cfg)['passes_development_screen']
    result['categories']['can']['rows']['candidate']['all']['segf1'] = .55
    verdict = decision(result, cfg)
    assert verdict['checks']['macro_segf1']
    assert not verdict['checks']['worst_category']
    assert not verdict['passes_development_screen']


def test_changed_maps_or_nonpositive_ci_reject_an_otherwise_positive_candidate():
    cfg, result = result_fixture()
    result['categories']['rice']['audit']['maps_byte_identical'] = False
    result['bootstrap']['macro_segf1_delta_ci95'][0] = 0.
    verdict = decision(result, cfg)
    assert not verdict['checks']['maps_byte_identical']
    assert not verdict['checks']['paired_ci']
    assert not verdict['passes_development_screen']
