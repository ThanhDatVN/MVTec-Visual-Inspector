import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from modal_benchmark_target import rank_reference


def test_rank_ties_and_top100_cutoff_use_displayed_scores():
    scores = [80.] * 99 + [70., 70., 60.]
    row = rank_reference(scores, 70.)
    assert row['reference_competition_rank'] == 100
    assert row['position_100_score'] == 70.
    assert row['gain_to_position_100_points'] == 0
    assert rank_reference(scores, 69.)['reference_competition_rank'] == 102
