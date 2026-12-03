import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_component_mask_core import normal_gate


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
