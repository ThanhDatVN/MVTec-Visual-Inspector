"""Summarize completed M01 pilots without presenting subset accuracy as a benchmark gain."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path("reports/studies/modal")
    pilots = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("pilot-*-b*.json"))]
    pilots = [p for p in pilots if p.get("status") == "completed"]
    base = [p for p in pilots if p["identity"]["tile_batch"] == 2]
    if not base:
        raise ValueError("no completed baseline pilots")
    if {p["gpu"] for p in base} != {"L4", "A10", "L40S"}:
        raise ValueError("complete all three GPU baselines before choosing hardware")
    if len({p["identity"]["selection_hash"] for p in pilots}) != 1:
        raise ValueError("pilot selections differ; the jobs are not comparable")
    original = next(p for p in base if p["gpu"] == "L4")
    reference = {(r["category"], r["method"]): r for r in original["rows"]}
    comparisons = []
    for p in pilots:
        errors = [abs(r[m] - reference[(r["category"], r["method"])][m]) for r in p["rows"]
                  for m in ("image_auroc", "aupro_005", "segf1_3sigma")]
        dino = [r for r in p["rows"] if r["method"] == "tiled_knn"]
        comparisons.append({"gpu": p["gpu"], "batch": p["identity"]["tile_batch"],
                            "seconds": p["seconds"], "active_compute_usd": p["estimated_active_compute_usd"],
                            "mean_dino_p95_ms": sum(r["p95_ms"] for r in dino) / len(dino),
                            "max_metric_difference": max(errors), "numeric_gate": max(errors) <= .003})
    eligible = [p for p in base if next(r for r in comparisons
                                      if r["gpu"] == p["gpu"] and r["batch"] == 2)["numeric_gate"]]
    cheapest = min(eligible, key=lambda p: p["estimated_active_compute_usd"])
    selected_row = next(r for r in comparisons if r["gpu"] == cheapest["gpu"] and r["batch"] == 2)
    alternatives = [r for r in comparisons if r["gpu"] == cheapest["gpu"] and r["batch"] != 2
                    and r["numeric_gate"] and (
                        r["mean_dino_p95_ms"] <= selected_row["mean_dino_p95_ms"] * .70
                        or r["active_compute_usd"] <= selected_row["active_compute_usd"] * .75)]
    chosen_batch = min(alternatives, key=lambda r: r["mean_dino_p95_ms"])["batch"] if alternatives else 2
    summary = {"stage": "M01", "role": "development_hardware_pilot", "comparisons": comparisons,
               "numeric_reference": "L4 tile batch 2",
               "provisional_gpu": cheapest["gpu"],
               "provisional_tile_batch": chosen_batch,
               "estimated_active_compute_usd": sum(p["estimated_active_compute_usd"] for p in pilots),
               "accuracy_improvement_established": False,
               "limitations": ["16 training normals/category; DINO banks are smaller than the final 100k banks",
                               "12 timed images/category; warm model-only latency excludes decoding",
                               "active compute estimates exclude build, startup, idle, CPU preparation and storage"]}
    (root / "pilot-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    text = ["# Modal pilot results", "", "Date: 2026-12-02. Stage M01; development hardware pilot.", "",
            "The selection was frozen before GPU runs in `configs/experiments/modal/pilot-v1.yaml`.",
            "Each category uses 16 training normals, 8 validation normals and 12 test_public images.",
            "No private images or test-fitted parameters are used.", "",
            "| GPU | Tile batch | Total active seconds | Estimated active USD | Mean DINO p95 ms | Maximum metric delta | Numeric gate |",
            "|---|---:|---:|---:|---:|---:|---|"]
    for r in comparisons:
        text.append(f"| {r['gpu']} | {r['batch']} | {r['seconds']:.1f} | {r['active_compute_usd']:.4f} | "
                    f"{r['mean_dino_p95_ms']:.1f} | {r['max_metric_difference']:.6f} | {r['numeric_gate']} |")
    text += ["", "Provisional GPU by measured active job cost among numeric-gate qualifiers: **" + cheapest["gpu"] + "**.", "",
             "The numeric gate compares image AUROC, AU-PRO@0.05 and SegF1 on identical pilot images.",
             "Its reference is the original L4 batch-2 run.",
             "It checks arithmetic consistency; these small-subset metrics do not establish an accuracy gain.", "",
             f"Tile batch retained for the next baseline: **{chosen_batch}**. A batch change must reduce",
             "mean DINO p95 by at least 30% or active job cost by at least 25%, while passing the numeric gate.",
             "Single-run fit/cost differences also contain startup and host variability; replicate before adoption.", "",
             "DINO banks contain about 11-12k patches/block here; the final recipe permits 100k.",
             "Confirm the GPU and batch choice on full banks before adopting a production recipe.", "",
             "Latency is warm model-only p95 over 12 images/category, excluding decoding. Cost estimates",
             "use live workspace rates and active worker duration. They exclude startup, idle, image builds,",
             "CPU preparation, storage and failed calls; the reservation ledger and billing snapshot track those separately.", "",
             "Per-category numbers and identities are in [studies/modal/](studies/modal/).", "",
             "Next gate: reproduce full-data v6 components, then screen head/reconstruction/speed candidates",
             "under [the research plan](../docs/15-modal-experiment-and-development-plan.md).", ""]
    if (root / "numeric-rank-diagnostic.json").is_file():
        diagnostic = json.loads((root / "numeric-rank-diagnostic.json").read_text())
        text += ["## Hardware arithmetic finding", "",
                 "On walnuts, DINO image AUROC is 0.805556 on L4/A10 and 0.833333 on L40S.",
                 "L40S changes three normal/anomalous pair orders relative to L4, with a net increase",
                 "equivalent to one pair out of 36. This is not a measured accuracy regression.",
                 "The absolute metric-consistency gate nevertheless flags it; A10 is the provisional baseline device.",
                 f"Maximum L40S image-score difference: {diagnostic['L40S']['maximum_image_score_difference']:.6f}.",
                 "A10 also changes two pair orders that cancel in AUROC. Equal summary metrics do not imply",
                 "bit-identical predictions. Use fixed-bank raw-map comparisons and the larger dataset in M02",
                 "to distinguish numerical rank sensitivity from meaningful generalization effects.", ""]
    if (root / "image-control.json").is_file():
        control = json.loads((root / "image-control.json").read_text())
        rows = [r for r in control["rows"] if r["condition"] == "all"]
        fp, n0 = sum(r["fp"] for r in rows), sum(r["fp"] + r["tn"] for r in rows)
        tp, n1 = sum(r["tp"] for r in rows), sum(r["tp"] + r["fn"] for r in rows)
        text += ["## Image decision control", "",
                 "A separate CPU-only analysis calibrates the maximum of the P95-normalized maps",
                 "underlying v5/v6 masks. This is an image-score control, not the v6 learned-head map.",
                 "It uses full stored predictions, normal validation calibration and no input guards.", "",
                 "| Category | Image AUROC | False alarms | Recall |", "|---|---:|---:|---:|"]
        for row in rows:
            text.append(f"| {row['category']} | {row['image_auroc']:.3f} | {row['fpr']:.1%} | {row['recall']:.1%} |")
        text += ["", f"Pooled FPR: {fp}/{n0} = {fp/n0:.1%}. Pooled recall: {tp}/{n1} = {tp/n1:.1%}.",
                 "The requested 1% calibration target is unattainable in every category; effective bounds",
                 "are relaxed and recorded. The shift-sensitive operating point remains a research target.",
                 "These are development results from already-used AD2 data, not a new confirmation.", ""]
    if (root / "verification.json").is_file():
        verification = json.loads((root / "verification.json").read_text())
        text += ["## Verification", "", verification["stdout"].strip().splitlines()[-1], "",
                 "The CPU suite ran in the same Linux image as the pilots. Additional local checks cover",
                 "credential isolation, stale-cache rejection, synthetic seed identity and checkpoint checksums.",
                 "The existing Windows torch installation remains unsuitable for local deep-model execution.", ""]
    if (root / "billing-latest.json").is_file():
        billing = json.loads((root / "billing-latest.json").read_text())
        compute = float(billing["metered_cost_breakdown"].get("Ephemeral Apps", 0))
        credit = abs(float(billing["adjustments"].get("Credits", 0)))
        text += ["## Billing snapshot", "",
                 f"Captured at {billing.get('captured_at_utc', 'unknown')} (UTC). Modal reports",
                 f"{compute:.4f} USD in ephemeral-app compute and {credit:.2f} USD in credit adjustments.",
                 f"Net billed cost is {float(billing['billed_cost']):.2f} USD. Billing collection may lag execution.",
                 "The 4 USD pilot ceiling includes startup and preparation; active-worker estimates in the table",
                 "are a narrower measurement and should not be read as the whole invoice.", ""]
    Path("reports/15-modal-pilot.md").write_text("\n".join(text), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
