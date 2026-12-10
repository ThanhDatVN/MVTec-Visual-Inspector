import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_subspace_report import decision


def test_map_pilot_requires_all_categories_and_shift_preservation():
    cfg = {'categories': ['can'], 'decision': {'macro_aupro_delta_min': .03, 'worst_category_aupro_delta_min': -.03,
                                              'regular_shift_macro_delta_min': 0}}
    row = {'aupro_005': {'knn': {'all': .4, 'regular': .4, 'shift': .4}, 'pca': {'all': .45, 'regular': .5, 'shift': .39}}}
    result = {'categories': {'can': row}}
    answer = decision(result, cfg)
    assert answer['checks']['macro_aupro']
    assert not answer['checks']['regular_shift']
    assert not answer['passes_matched_map_pilot']
    row['aupro_005']['pca']['shift'] = .41
    assert decision(result, cfg)['passes_matched_map_pilot']
    assert not decision(result, {**cfg, 'categories': ['can', 'wallplugs']})['passes_matched_map_pilot']
