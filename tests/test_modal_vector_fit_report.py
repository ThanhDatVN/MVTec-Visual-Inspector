import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_vector_fit_report import decisions


def test_calibration_failure_cannot_be_bypassed_by_omitting_a_category():
    result = {'categories': {'can': {'status': 'stopped_calibration'}}, 'all_calibration_passed': False}
    answer = decisions(result, {'categories': ['can', 'sheet_metal', 'wallplugs']})
    assert not answer['passes_development_pilot']
    assert answer['missing_public_categories'] == ['can', 'sheet_metal', 'wallplugs']


def test_regular_shift_and_both_controls_are_required():
    import copy

    rules = {'macro_segf1_gain_vs_scalar_and_m02_min': .015, 'worst_category_segf1_delta_min': -.03,
             'macro_classf1_delta_min': 0, 'normal_image_fpr_increase_max': .05,
             'regular_and_shift_macro_segf1_delta_min': 0}
    row = {s: {'segf1': .5, 'classf1': .7, 'normal_image_fpr': .1} for s in ('all', 'regular', 'shift')}
    vector = copy.deepcopy(row)
    for metrics in vector.values():
        metrics['segf1'] = .52
    result = {'categories': {'can': {'status': 'evaluated', 'rows': {'scalar': row, 'vector': vector}, 'anchor': row}}, 'all_calibration_passed': True}
    cfg = {'categories': ['can'], 'decision': rules}
    assert decisions(result, cfg)['passes_development_pilot']
    result['categories']['can']['anchor'] = copy.deepcopy(row)
    result['categories']['can']['anchor']['shift']['segf1'] = .53
    answer = decisions(result, cfg)
    assert not answer['passes_development_pilot']
    assert not answer['checks']['m02/regular_shift']
    assert answer['checks']['scalar/regular_shift']
