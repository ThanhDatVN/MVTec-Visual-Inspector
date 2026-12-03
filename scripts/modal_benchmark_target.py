"""Public, read-only MVTec leaderboard targets; no submission or account access."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

SOURCE = 'https://www.benchmark.mvtec.com/v1/leaderboard'
CACHE = Path('artifacts/modal/benchmark-readonly/leaderboard.json')
ROOT = Path('reports/studies/modal/benchmark-target-20261203')


def rank_reference(scores, reference):
    if len(scores) < 100 or not all(math.isfinite(v) for v in [*scores, reference]):
        raise ValueError('at least 100 finite leaderboard means required')
    ordered = sorted(scores, reverse=True)
    return {'reference_v6_score': reference, 'reference_competition_rank': 1 + sum(v > reference for v in scores),
            'position_100_score': ordered[99], 'gain_to_position_100_points': max(0., round(ordered[99] - reference, 8)),
            'reference_to_cutoff_points': round(reference - ordered[99], 8)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    if args.refresh:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE, timeout=30) as response:
            CACHE.write_bytes(response.read())
    raw = CACHE.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list) or not all(isinstance(r.get('methodName'), str) for r in rows):
        raise ValueError('unexpected public leaderboard schema')
    with Path('reports/studies/ad2-server/server_means.csv').open(newline='', encoding='utf-8-sig') as stream:
        references = {r['split']: r for r in csv.DictReader(stream) if r['recipe'] == 'v6'}
    fields = {'SegF1': 'segf1', 'AucPro': 'aupro_005', 'ClassF1': 'classf1'}
    ref = {name + suffix: float(references[split][field]) for name, field in fields.items()
           for suffix, split in (('', 'test_private'), ('Mixed', 'test_private_mixed'))}
    distributions = {metric: sorted((r[metric]['avgScore'] for r in rows), reverse=True) for metric in ref}
    targets = {metric: rank_reference(scores, ref[metric]) for metric, scores in distributions.items()}
    observed = datetime.fromtimestamp(CACHE.stat().st_mtime, timezone.utc)
    bundle = Path('artifacts/modal/benchmark-readonly/index-But0_l4L.js')
    script = bundle.read_text(encoding='utf-8')
    default_sort = 'M.useState([{id:"AucPro_avgScore",desc:!0}])'
    if default_sort not in script:
        raise ValueError('previously observed general-table default sort is no longer verified')
    receipt = {'source': SOURCE, 'observed_at_utc': observed.isoformat(),
               'observed_at_asia_saigon': observed.astimezone(timezone(timedelta(hours=7))).isoformat(),
               'source_sha256': hashlib.sha256(raw).hexdigest(), 'result_entries': len(rows),
               'unique_method_name_strings': len({r['methodName'] for r in rows}),
               'scope': 'all entries returned by public general leaderboard; not challenge-filtered or deduplicated by team',
               'rank_rule': '1 + count of strictly greater displayed scores; ties share competition rank',
               'targets': targets, 'default_general_table_sort': 'AucPro_avgScore descending',
               'frontend_evidence': {'url': 'https://benchmark.mvtec.com/assets/index-But0_l4L.js',
                                     'sha256': hashlib.sha256(bundle.read_bytes()).hexdigest(), 'observed_sort_initializer': default_sort},
               'public_entries_matching_all_six_rounded_v6_scores': [r['methodName'] for r in rows if all(abs(r[m]['avgScore'] - score) < .005 for m, score in ref.items())],
               'entry_identity_confirmed': False, 'new_private_evaluations': 0, 'published_rank_of_user_established': False,
               'per_category_private_scores_used': False}
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'targets.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    (ROOT / 'score-distributions.json').write_text(json.dumps(distributions), encoding='utf-8')
    lines = ['# MVTec leaderboard targets for the next research stage', '',
             f"Observed {receipt['observed_at_asia_saigon']} from the [public MVTec API]({SOURCE}). **{len(rows)} result entries**.", '',
             'The previous v6/S2 upload was scored on benchmark.mvtec.com on 2026-10-15. Its means are retained in `studies/ad2-server/server_means.csv`.',
             'The general table defaults to descending private AU-PRO; users can sort other metric columns. Challenge tables apply separate filters and rules.',
             'The top-100 objective therefore needs an explicit metric. Improving SegF1 alone does not establish top 100 under the default AU-PRO ordering.', '',
             '| Metric | v6 server mean | Equivalent rank among current displayed means | Position 100 score | Gain needed in points |',
             '|---|---:|---:|---:|---:|']
    for metric, row in targets.items():
        lines.append(f"| {metric} | {row['reference_v6_score']:.2f} | {row['reference_competition_rank']} | {row['position_100_score']:.2f} | {row['gain_to_position_100_points']:.2f} |")
    lines += ['', 'Ranks compare the recorded rounded v6 means with this snapshot. They are not a confirmed placement of the published project entry.',
              'The public entry `D - PatchCore` matches all six rounded means; that numerical match alone does not prove ownership or submission identity.',
              'These counts include all returned results, rather than unique teams or challenge-eligible methods. The cutoffs can change with new entries.',
              'Sorted scalar score distributions and source hashes are saved for independent cutoff/rank checks. Private category-level feedback is not used.', '',
              '## Consequences for experiments', '',
              '- For private SegF1, the current cutoff is 1.11 points above v6; preserve the mixed split while improving masks.',
              '- For default private AU-PRO, the gap is 14.28 points. Prioritize a stronger continuous-map supplier and compare it directly with LR2/v6,',
              '  holding masks fixed while evaluating that question. Native CNN ranking gains from a subset pilot do not establish this larger gain.',
              '- Test normal-subspace PCA with the current H+ first. It removes the need to learn a synthetic decoder and supplies a distinct anomaly signal.',
              '  The original [SubspaceAD paper](https://arxiv.org/abs/2602.23013) uses PCA reconstruction residuals on frozen normal features.',
              '  The [RIIPS challenge implementation](https://github.com/riips/VAND4.0_IndustrialTrack_Regular) uses native DINOv3 7B with PCA EV 0.99.',
              '  An H+ pilot is an adaptation; it cannot claim the performance of the 7B submission. Only profile a larger GPU after a bounded normal-only feasibility check.',
              '- Keep full-dimensional ISVL++ as a separate released reference. Its decoder/synthesis/postprocessing and threshold bundle differ from the current retrieval head.', '',
              'No new server upload, private evaluation or production change was performed for this snapshot.', '']
    Path('reports/24-mvtec-leaderboard-targets.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({'entries': len(rows), 'targets': targets, 'public_score_matches': receipt['public_entries_matching_all_six_rounded_v6_scores']}, indent=2))


if __name__ == '__main__':
    main()
