"""Report M02 component checks separately from reproduction of the learned v6 head."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path('reports/studies/modal')
    records = [json.loads(p.read_text(encoding='utf-8'))
               for p in sorted((root / 'baseline').glob('*-evaluate.json'))]
    bundles = json.loads((root / 'baseline-bundles.json').read_text(encoding='utf-8'))
    ledger_path = Path('artifacts/modal/baseline/ledger.jsonl')
    ledger = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
    requested = [b['category'] for b in bundles]
    completed = [r['category'] for r in records]
    failures = [r['category'] for r in records if not r['numeric_gate']]
    status = 'numeric_gate_failed' if failures else ('components_passed' if set(completed) == set(requested)
                                                    else 'in_progress')
    batch_path = root / 'baseline/batch-status.json'
    batch = json.loads(batch_path.read_text()) if batch_path.exists() else None
    if batch and batch['status'] == 'failed':
        status = 'execution_failed'
    active = 0.
    completed_entries = {(e['category'], e['action']): e for e in ledger}
    for entry in completed_entries.values():
        path = root / 'baseline' / f"{entry['category']}-{entry['action']}.json"
        if path.is_file():
            active += json.loads(path.read_text())['seconds'] * entry['hourly_usd'] / 3600
    summary = {'stage': 'M02a', 'status': status, 'requested': requested, 'evaluated': completed,
               'failed_categories': failures, 'v6_learned_head_reproduced': False,
               'accuracy_improvement_established': False,
               'reserved_usd': sum(e['reserved_usd'] for e in ledger),
               'estimated_active_compute_usd': active, 'controller': batch, 'rows': records}
    (root / 'baseline-summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    text = ['# Full-bank Modal component reproduction', '', 'Date: 2026-12-02; stage M02a.', '',
            f"Status: **{status}**. Evaluated {len(records)}/{len(requested)} categories.", '',
            'Protocol: `configs/experiments/modal/baseline-v1.yaml`, frozen in commit `1d45db3`.',
            'The CPU data-transport amendment was committed in `3614531`; model settings and input bytes are unchanged.',
            'A10, tile batch 2, seed 0; full train normals, validation normals and test_public.',
            'All dataset contents match the M00 frozen manifest. Private splits are excluded.', '',
            'The AD 2 public tests have already been used for development; this is not a new held-out evaluation.', '',
            '| Category | Component | Reference AU-PRO | Current AU-PRO | Delta | Reference SegF1 | Current SegF1 | Delta | Gate |',
            '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for record in records:
        for row in record['rows']:
            ref, cur = row['metrics']['reference'], row['metrics']['current']
            text.append(f"| {record['category']} | {row['method']} | {ref['aupro_005']:.6f} | "
                        f"{cur['aupro_005']:.6f} | {row['difference']['aupro_005']:+.6f} | "
                        f"{ref['segf1_3sigma']:.6f} | {cur['segf1_3sigma']:.6f} | "
                        f"{row['difference']['segf1_3sigma']:+.6f} | {row['numeric_gate']} |")
    text += ['', 'Metrics use the same evaluator on both historical and current float16 stored maps.',
             'The absolute per-component AU-PRO/SegF1 tolerance is 0.003. Image identities must match.',
             'A failed category stops subsequent categories until its discrepancy is explained.', '',
             '**The learned v6 head has not been reproduced by this component check.**',
             'This stage checks reproducibility; it does not establish an accuracy improvement.', '',
             f"Reserved compute envelope: {summary['reserved_usd']:.3f} USD of the 8 USD stage cap.",
             f'Estimated completed active compute: {active:.3f} USD; excludes unrecorded failed calls, startup, idle and storage.',
             'Unfinished calls retain their full reservation. Billing can lag execution.', '',
             'Raw maps and fitted banks remain in the private Modal result volume.',
             'Per-category metrics and provenance: [studies/modal/baseline/](studies/modal/baseline/).', '']
    Path('reports/16-modal-full-bank-baseline.md').write_text('\n'.join(text), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
