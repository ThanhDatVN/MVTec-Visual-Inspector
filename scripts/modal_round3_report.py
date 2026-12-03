"""Build an evidence-linked Round 3 report from completed, source-audited receipts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path('reports/studies/modal')
STUDIES = ['round3-eight-preflight', 'round3-normal-pairs', 'round3-context', 'round3-adapter', 'round3-decoder', 'round3-eight']


def read(path):
    return json.loads(path.read_text())


def macro(rows, key, subset='all'):
    return sum(row[key][subset] for row in rows.values()) / len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    status = {s: read(ROOT / s / 'status.json') if (ROOT / s / 'status.json').exists() else {'status': 'pending'} for s in STUDIES}
    complete = all(r['status'] == 'completed' for r in status.values())
    if args.require_complete and not complete:
        raise ValueError('some studies are unfinished: ' + json.dumps(status))
    for study in STUDIES:
        path = ROOT / study / 'final-billing-and-apps.json'
        if path.exists():
            receipt = read(path)
            if not all(receipt['source_checks'].values()) or any(int(a['tasks']) for a in receipt['apps']):
                raise ValueError('source or shutdown audit failed')
        elif args.require_complete:
            raise ValueError('missing final shutdown/source receipt: ' + study)
    lines = ['# Round 3: contextual retrieval, normal adaptation, reconstruction and eight-category 7B confirmation', '',
             'Registered and executed on 2026-12-03, Asia/Saigon. Read dates in individual receipts for later completion.', '',
             'Research only: production `src/` and recipes are unchanged. No private submission or top-100 claim.',
             'Historical M02 rice reproduction gate remains FAIL (delta -0.0030538, 7/8 passed); no v6/LR2 cache reproduction has been established.', '',
             '## Scope and preregistration', '',
             'R11 fixed bounded composition was already observed on two development categories: macro AU-PRO 0.7034463024 versus 0.6206961148.',
             '`F7 = B + 0.1*clip(PCA7B-1, 0, 3)*(B>=1)`, with `B=max(nativeCNN/P95, frozenM02DINO/P95)`.',
             'The new two-category branches use the same 264 previously used public images. The eight-category extension uses 1,084 public images; none is an untouched test set.',
             'No test-selected weights, thresholds, learning rates, ranks, spatial radii or checkpoints. All normal gates precede new public feature queries.', '',
             '| Study | Account | State | Phase |', '|---|---:|---|---|']
    for s, row in status.items():
        launch = read(ROOT / s / 'launch.json')
        lines.append(f'| [{s}](studies/modal/{s}/launch.json) | {launch["payload"]["contract"]["account"]} | {row["status"]} | {row.get("phase", "")} |')
    profile = ROOT / 'round3-eight-preflight/profile.json'
    if profile.exists():
        row = read(profile)
        assert row['test_images_opened'] == 0 and not row['accuracy_evaluated']
        lines += ['', '## Eight-category normal geometry', '',
                  'Pinned public timm DINOv3 7B weights, native rectangular frames, edge padding to a multiple of 16, blocks38/39. A100-80GB BF16 encoder; allocated memory excludes driver/reserved memory.', '',
                  '| Category | Native W x H | Forward seconds | Allocated GiB | Pass |', '|---|---|---:|---:|---|']
        for c, r in row['categories'].items():
            lines.append(f'| {c} | {r["native"][0]} x {r["native"][1]} | {r["seconds"]:.4f} | {r["peak_vram_gib"]:.4f} | {r["passed"]} |')
        lines += ['', 'One largest selected normal frame per category after a 256px warmup. These are feasibility observations, not accuracy or sustained end-to-end throughput.']
    lines += ['', '## Normal-only feature pairs', '',
              'Same64 original R3 normals/category, 1,024 lattice positions per full native frame, gains0.75/1.25 using rounded clipped uint8 RGB.',
              'First48 originals fit, last16 hold out, in the frozen R3 order; every gain of an original shares its role. Regular features reuse the original cache.', '',
              '| Category | Fit originals | Holdout originals | Gain1 replay relative RMS | Pass |', '|---|---:|---:|---|---|']
    for p in sorted((ROOT / 'round3-normal-pairs').glob('*/pairs-receipt.json')):
        r = read(p)
        fit = {x['id'] for x in r['records'] if x['role'] == 'fit'}
        hold = {x['id'] for x in r['records'] if x['role'] == 'holdout'}
        assert not fit & hold and len(fit) == 48 and len(hold) == 16
        lines.append(f'| {p.parent.name} | {len(fit)} | {len(hold)} | {r["regular_replay_relative_rms"]} | {r["passed"]} |')
    lines += ['', '## Isolated two-category branches', '',
              '[CPR](https://arxiv.org/abs/2308.06748) motivates image histogram retrieval followed by nearby spatial matching. R17 tests full65536-pool global NN, radius0.15, and top8 normal images plus radius0.15, with no learned CPR metric or foreground model.',
              '[ReConPatch](https://arxiv.org/abs/2305.16713v3) motivates adapting frozen descriptors. R18 tests a near-identity rank64 linear adapter trained with gain consistency and normal relation preservation, against a matched cosine-NN bank with identical point identities from48 originals. It is not the paper objective or a reproduction.',
              '[Dinomaly2](https://arxiv.org/abs/2510.17611v3) motivates normal feature reconstruction. R19 isolates dropout0 versus0.2 in a small CNN feature MLP512-128-512. This diagnostic does not reproduce its transformer decoder architecture.', '',
              'Each branch needs macro AU-PRO +0.015, worst category >=-0.02 and nonnegative regular/shift macro deltas against its matched control, and candidate macro >= original CNN.',
              'Only a passing primary branch may add its registered bounded bonus to F7. No unconditional stacking or post-result weight search.', '']
    summary = {'status': status, 'all_completed': complete, 'production_promotion': False, 'top100_established': False, 'branches': {}}
    for study in ('round3-context', 'round3-adapter', 'round3-decoder'):
        folder = ROOT / study
        cfg = read(folder / 'launch.json')['payload']['contract']
        lines += [f'### {study}', '']
        for p in sorted(folder.glob('*/fit-receipt.json')):
            row = read(p)
            for name, model in row.get('models', {}).items():
                lines.append(f'- {p.parent.name}/{name}: normal holdout loss {model["initial"]["loss"]:.8f} -> {model["selected"]["loss"]:.8f}, selected step {model["selected_step"]}; fit pass={model["passed"]}.')
        path = folder / 'result.json'
        if not path.exists():
            lines += ['', f'No final metric result yet: {status[study]}.', '']
            continue
        result = read(path)
        rows = result['categories']
        summary['branches'][study] = result
        names = ['cnn', 'control', 'f7'] + cfg['map_names']
        lines += ['', '| Scorer | Macro all | Macro regular | Macro shift |', '|---|---:|---:|---:|']
        for name in names:
            lines.append(f'| {name} | {macro(rows, name):.10f} | {macro(rows, name, "regular"):.10f} | {macro(rows, name, "shift"):.10f} |')
        lines += ['', '| Category | Matched control | Candidate | Delta |', '|---|---:|---:|---:|']
        for c, row in rows.items():
            a, b = row[cfg['primary_control']]['all'], row[cfg['primary_candidate']]['all']
            lines.append(f'| {c} | {a:.10f} | {b:.10f} | {b-a:+.10f} |')
        verdict = result['primary_gate']
        lines += ['', f'Primary gate: **{verdict["passes_fusion_pilot"]}**. Checks: `{json.dumps(verdict["checks"], sort_keys=True)}`.',
                  f'Conditional fusion evaluated: **{result["fusion_evaluated"]}**.', '']
        if result['fusion_evaluated']:
            for name in ('f7', 'combined'):
                lines.append(f'- {name}: macro AU-PRO {macro(result["fusion"], name):.10f}.')
            lines += [f'Fusion gate: `{json.dumps(result["fusion_gate"], sort_keys=True)}`.', '']
    path = ROOT / 'round3-eight/result.json'
    if path.exists():
        result = read(path)
        summary['eight_category'] = result
        rows = {c: r['aupro_005'] for c, r in result['categories'].items()}
        lines += ['## Eight-category fixed composition', '',
                  'R3 numerical CNN fork changes only data-root routing and separation of normal/public stages. R11 PCA compute fork changes only data-root routing; native features/scoring reuse the frozen implementation.',
                  'All CNN banks and all7B normal calibrations precede new public features. Four workers maximum per phase; a single controller reserves42 unique slots before any spawn.', '',
                  '| Category | B control | PCA alone | Replacement | Bounded primary | Primary delta |', '|---|---:|---:|---:|---:|---:|']
        for c, row in rows.items():
            lines.append(f'| {c} | {row["control"]["all"]:.10f} | {row["pca"]["all"]:.10f} | {row["replacement"]["all"]:.10f} | {row["bounded"]["all"]:.10f} | {row["bounded"]["all"]-row["control"]["all"]:+.10f} |')
        lines += ['', '| Scorer | Macro all | Macro regular | Macro shift |', '|---|---:|---:|---:|']
        for name in ('cnn', 'control', 'pca', 'replacement', 'bounded'):
            lines.append(f'| {name} | {macro(rows, name):.10f} | {macro(rows, name, "regular"):.10f} | {macro(rows, name, "shift"):.10f} |')
        for group, cats in [('reused R11 two categories', ['sheet_metal', 'wallplugs']), ('six category extensions', [c for c in rows if c not in ('sheet_metal', 'wallplugs')])]:
            group_rows = {c: rows[c] for c in cats}
            lines += ['', f'{group}: B={macro(group_rows, "control"):.10f}, bounded={macro(group_rows, "bounded"):.10f}, delta={macro(group_rows, "bounded")-macro(group_rows, "control"):+.10f}.']
        lines += ['', f'Primary gate: `{json.dumps(result["primary_gate"], sort_keys=True)}`.',
                  f'Two-category CNN/B exact metric replay: **{result["control_replay_passed"]}**.', '',
                  'Fixed normal-calibrated P95x1.3 / unchanged v5 morphology; binary masks are counted, not exported as a submission.', '',
                  '| Category | B SegF1 | Bounded SegF1 | B ClassF1 | Bounded ClassF1 |', '|---|---:|---:|---:|---:|']
        for c, row in result['categories'].items():
            a, b = row['masks']['control']['all'], row['masks']['bounded']['all']
            lines.append(f'| {c} | {a["segf1"]:.8f} | {b["segf1"]:.8f} | {a["classf1"]:.8f} | {b["classf1"]:.8f} |')
    lines += ['', '## Budget and shutdown', '',
              'Account3 reconciliation retains every historical reservation, including failed/unmatched calls: $15.3668334028 held, $6 new stage caps, plus $1 unmetered reserve, within the $24 allocation and $25 main guard.',
              'The R10 failure snapshot is already in its combined receipt and is not counted twice. Closed unspent experiment caps are released; reservations are retained.', '',
              '| Study | Cap USD | Held USD | Completed worker active USD | Failed worker active USD | Unmatched reservations | Zero tasks verified |', '|---|---:|---:|---:|---:|---:|---|']
    for study in STUDIES:
        path = ROOT / study / 'budget-ledger.json'
        if not path.exists():
            continue
        row = read(path)
        final = ROOT / study / 'final-billing-and-apps.json'
        lines.append(f'| {study} | {row["cap_usd"]:.2f} | {row["held_reservations_usd"]:.6f} | {row["measured_active_usd"]["completed"]:.6f} | {row["measured_active_usd"]["failed"]:.6f} | {len(row.get("reservations_without_attempt_receipt", []))} | {final.exists()} |')
    lines += ['', 'Worker active costs exclude controller, startup/build, storage and egress and are not invoices. SDK metered gross is separately preserved in each final receipt. Unmatched reservations are not evidence of zero cost.', '',
              '## Validation and limits', '',
              'Local Ruff checks pass. Sixteen targeted tests cover streaming moments, PCA/OAS numerical checks, native lattice geometry, fusion gates and budget helpers.',
              'An AST scope check confirms that the two eight-category numerical forks contain only the registered routing/stage changes. A42-slot reservation simulation holds $13.9295426042 under the $14 cap and rejects an extra900s A100 slot.',
              'Cloud checks include gain1 descriptor replay, R3 normal NN replay, full-frame finite maps, normal-only checkpoint selection, matched initialization, frozen CNN/B/F7 map/metric replay and source SHA checks.',
              'Single training seed0; reused public development data; no confidence interval for private performance. These results cannot establish a private leaderboard rank or reproduce missing historical v6/LR2 caches.', '']
    Path('reports/32-round3-multibranch.md').write_text('\n'.join(lines), encoding='utf-8')
    (ROOT / 'round3-summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps({'report': 'reports/32-round3-multibranch.md', 'all_completed': complete, 'finished_metric_branches': list(summary['branches'])}))


if __name__ == '__main__':
    main()
