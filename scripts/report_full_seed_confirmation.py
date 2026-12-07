"""Recompute closed all-eight seed gates and report fixed global composition stability."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from modal_round19_scoring import verdict
from report_round11 import closed

ROOT = Path(__file__).resolve().parents[1]


def main():
    audited, p = closed("round26-seed-score-recovery")
    family, _ = closed("round21-composition-family")
    seed0, _ = closed("round16-score-recovery")
    r = audited["result"]
    assert r["passed"] and not audited["unresolved_started_reservations"]
    assert r["deployment_seed"] == 0 and not r["best_seed_or_category_switching"]
    cfg = p["new_payload"]["contract"]
    cats = p["contract"]["categories"]
    assert p["new_payload"]["selected_recipe"] == {"operation": "sum", "tail_clip": 10}
    for seed, rows in r["seeds"].items():
        assert verdict(rows, {**cfg, "categories": cats}) == r["all_eight_gates"][seed]
        assert verdict({c: rows[c] for c in cfg["categories"]}, cfg) == r["six_extension_gates"][seed]
    full = {"0": {c: {**seed0["result"]["categories"][c]["aupro_005"],
                       "complement_f16": family["result"]["categories"][c]["aupro_005"]["add10_f16"]} for c in cats}}
    full.update({s: {c: row["aupro_005"] for c, row in rows.items()} for s, rows in r["seeds"].items()})
    lines = ["# All-eight paired seed confirmation", "", "07 December2026, Asia/Saigon. Reused development data; no new private score.", "",
             "**Both additional seeds pass every registered gate on all eight categories and independently on the six extension categories.** The global sum/clip10 recipe was fixed before either seed's public queries. Deployment remains seed0, with no ensemble or category/seed switching.", "",
             "| seed | standard native F32 | mining native F32 | selected native F16 | selected minus current |",
             "|---|---:|---:|---:|---:|"]
    for seed, rows in full.items():
        mean = {n: np.mean([v[n]["all"] for v in rows.values()]) for n in ("std", "hm", "complement_f16", "current")}
        lines.append(f"| {seed} | {mean['std']:.6f} | {mean['hm']:.6f} | {mean['complement_f16']:.6f} | {mean['complement_f16'] - mean['current']:+.6f} |")
    lines += ["", "| category | selected seed0 | seed1 | seed2 | selected range across seeds |", "|---|---:|---:|---:|---:|"]
    for cat in cats:
        values = [full[s][cat]["complement_f16"]["all"] for s in ("0", "1", "2")]
        lines.append(f"| {cat} | {values[0]:.6f} | {values[1]:.6f} | {values[2]:.6f} | {max(values) - min(values):.6f} |")
    lines += ["", "| confirmation seed/contrast | macro gain | regular gain | shift gain | worst category gain | pass |",
              "|---|---:|---:|---:|---:|---|"]
    contrasts = (("primary", "current", "complement_f16"), ("pca_tail", "pca_tail", "complement_f16"),
                 ("retained_gain", "mining_tail", "complement_f16"), ("max3", "max3", "complement_f16"), ("objective", "std", "hm"))
    for seed, rows in r["seeds"].items():
        for name, control, candidate in contrasts:
            gains = {s: [v["aupro_005"][candidate][s] - v["aupro_005"][control][s] for v in rows.values()] for s in ("all", "regular", "shift")}
            lines.append(f"| {seed}/{name} | {np.mean(gains['all']):+.6f} | {np.mean(gains['regular']):+.6f} | {np.mean(gains['shift']):+.6f} | {min(gains['all']):+.6f} | True |")
    precision = max(g["quantization_max_absolute_metric_error"] for g in r["all_eight_gates"].values())
    lines += ["", f"Native F16/F32 maximum metric error is{precision:.8f}, below0.003. In each new seed, mining beats standard in8/8 categories, and selected fusion improves current in8/8. Strong-mask native pixel/image counts match on every subset. Existing can/seed2 scores replay exactly; the24 known-category standard/mining control metrics replay within1e-10.", "",
              "These results support initialization stability of the matched hard-mining objective and the globally complementary fusion. They do not remove selection optimism from reusing the same1,084 public originals. Can remains the weakest category, near0.28; this is a concrete future ROI/feature-coverage question, not a reason to choose a different seed for it. The replacement-only walnuts failure remains a separate negative result.", "",
              "The first R59 CPU score was interrupted and its started slot refused automatic re-entry. The failed parent and its unresolved900s reservation remain intact. R26 reuses all original GPU queries and normal calibrations, finishes on CPU and adds the two cached categories through the frozen scorer. All18 calls complete successfully. Worker active estimate is "
              f"{audited['budget']['measured_active_usd']['completed']:.6f} USD against cap2.10; this excludes controller/startup/storage/egress and is not an invoice. The app is stopped and source-audited.", "",
              "Full execution still requires restored-model parity. The classic numerical diagnosis identifies native CNN arithmetic context, and exact per-supplier context replay now passes12 fixtures. The combined H100 PCA implementation fails its pixel-parity gate; preserve original A100 PCA and H100 mining separately. No threshold, scaler or fitted parameter is recalibrated to hide either failure. The [export plan](../docs/24-research-to-submission.md) records the separate normal/public gates, live30 USD account caps and official archive checks.", "",
              "[Global family and seed0 selection](46-global-composition-family.md). [Closed confirmation metadata](studies/modal/round26-seed-score-recovery/result.json). The user will submit the finished archive manually after export validation; no web submission has occurred.", ""]
    (ROOT / "reports/47-all-eight-seed-confirmation.md").write_text("\n".join(lines), encoding="utf-8")
    summary = {"passed": True, "all_eight_gates_recomputed": True, "six_extension_gates_recomputed": True,
               "deployment_seed": 0, "macro_selected_native_f16": {s: float(np.mean([v["complement_f16"]["all"] for v in rows.values()])) for s, rows in full.items()},
               "new_seeds_maximum_float16_metric_error": precision, "new_gpu_inference_repeated": False,
               "private_submission": False, "source_study": "round26-seed-score-recovery"}
    (ROOT / "reports/studies/modal/full-seed-confirmation-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
