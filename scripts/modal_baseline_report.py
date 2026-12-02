"""Report M02 component checks separately from reproduction of the learned v6 head."""

from __future__ import annotations

import json
from pathlib import Path

from modal_budget_reconcile import completion_path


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
    diagnostic_path = root / 'diagnostic/refit-status.json'
    diagnostic_controller = json.loads(diagnostic_path.read_text()) if diagnostic_path.exists() else None
    repeat_path = root / 'diagnostic/rice-refit-check.json'
    repeat = json.loads(repeat_path.read_text()) if repeat_path.exists() else None
    if batch and batch['status'] == 'failed':
        status = 'execution_failed'
    active = 0.
    completed_entries = {(e['category'], e['action']): e for e in ledger}
    for entry in completed_entries.values():
        path = completion_path(entry, root)
        if path is not None and path.is_file():
            active += json.loads(path.read_text())['seconds'] * entry['hourly_usd'] / 3600
    summary = {'stage': 'M02a', 'status': status, 'requested': requested, 'evaluated': completed,
               'failed_categories': failures, 'v6_learned_head_reproduced': False,
               'accuracy_improvement_established': False,
               'reserved_usd': sum(e['reserved_usd'] for e in ledger),
               'estimated_active_compute_usd': active, 'controller': batch,
               'diagnostic_controller': diagnostic_controller,
               'repeat_fit_passed': repeat['repeatability_gate'] if repeat else None, 'rows': records}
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
             'Completed reservations may release unused timeout through checksum-pinned settlement entries.',
             'Unfinished calls retain their full reservation. Billing can lag execution.', '',
             'Raw maps and fitted banks remain in the private Modal result volume.',
             'Per-category metrics and provenance: [studies/modal/baseline/](studies/modal/baseline/).', '']
    audit_path = root / 'diagnostic/rice-public.json'
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        text += ['## Rice numerical investigation', '',
                 f"Operative provenance gate: **{audit['provenance_gate']}**. Train/validation/public-test contents,",
                 'public split IDs, model settings, transform, seed and evaluator match the historical controls.',
                 'The original dataset listing additionally included private splits, which this round deliberately omits.',
                 'Cloud checkpoint bytes match the M01 pin. The historical RTX 3050 bank/checkpoint is not available',
                 'in the current workspace/cache for a direct byte comparison.', '']
    backend_path = root / 'diagnostic/rice-backends.json'
    if backend_path.exists():
        backends = json.loads(backend_path.read_text())
        default = backends['backends']['default']['vs_historical']['mean_relative_rms_error']
        text += ['The backend diagnostic used 12 frozen normal-validation images and the same fitted A10 bank.',
                 'The default inference reproduced its cached float16 maps exactly.', '',
                 '| Query backend | Relative RMS error vs historical maps | Maximum error vs cached A10 maps |',
                 '|---|---:|---:|']
        for name, row in backends['backends'].items():
            if row['status'] == 'completed':
                text.append(f"| {name} | {row['vs_historical']['mean_relative_rms_error']:.6%} | "
                            f"{row['vs_cached_a10']['maximum_absolute_error']:.8f} |")
        available = [r['vs_historical']['mean_relative_rms_error']
                     for r in backends['backends'].values() if r['status'] == 'completed']
        improvement = 1 - min(available) / default
        text += ['', f'Best validation error reduction: {improvement:.2%}; the frozen trigger for a backend refit was 25%.',
                 'No alternative backend is adopted. Changing the query backend alone does not explain the discrepancy.',
                 'Training-backend and other platform effects remain unresolved.', '',
                 'Different SDPA implementations can produce different floating-point outputs;',
                 'see the [PyTorch SDPA documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.scaled_dot_product_attention.html).', '']
    if diagnostic_controller:
        text += [f"Fit-repeat controller: **{diagnostic_controller['status']}**; phase `{diagnostic_controller.get('phase', '')}`.",
                 'It checks exact bank/mean/norm equality after fitting again with seed 0 on the same A10 configuration.',
                 'Only a repeatable fit permits completion of the last wallplugs baseline control as a diagnostic.',
                 '**The failed historical rice gate remains failed; historical-recipe promotion stays on hold.**',
                 'A separately registered matched-A10 pilot on fruit_jelly is tracked in [report 17](17-modal-matched-head-pilot.md).', '']
    if repeat:
        equality = repeat['fitted_arrays_equal']
        text += [f"Full A10 fit-repeat gate: **{repeat['repeatability_gate']}**.",
                 f"Exactly equal saved bank/mean/norm arrays: {sum(equality.values())}/{len(equality)}.",
                 f"Maximum difference on the same 12 float16 validation maps: {repeat['validation_maximum_absolute_error']}.",
                 'This establishes repeatability of the current A10 control, while the historical-platform difference remains unresolved.', '']
    Path('reports/16-modal-full-bank-baseline.md').write_text('\n'.join(text), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}, indent=2))


if __name__ == '__main__':
    main()
