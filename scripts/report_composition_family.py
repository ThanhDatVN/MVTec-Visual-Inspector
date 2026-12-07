"""Recompute the fixed global family selection from closed, source-audited receipts."""
from __future__ import annotations

import json
from pathlib import Path

from modal_composition_family import select
from modal_round18_complement import verdict
from report_round11 import closed

ROOT = Path(__file__).resolve().parents[1]


def main():
    baseline, _ = closed("round16-score-recovery")
    complement, cp = closed("round18-complement-screen")
    family, p = closed("round21-composition-family")
    assert not complement["unresolved_started_reservations"] and not family["unresolved_started_reservations"]
    assert complement["result"]["passed"]
    recomputed = verdict(complement["result"]["categories"], cp["contract"])
    assert all(complement["result"][k] == v for k, v in recomputed.items())
    result, cfg = family["result"], p["contract"]
    selection = select(result["categories"], cfg, validated_max3=complement["result"]["passed"])
    assert all(result[k] == v for k, v in selection.items())
    assert result["winner"] == "add10" and result["selected_recipe"] == {"operation": "sum", "tail_clip": 10}
    assert not result["category_or_seed_switching"] and result["deployment_seed"] == 0
    assert sum(r["images"] for r in result["categories"].values()) == 1084
    assert not result["mask_changes"] and not result["gpu_inference_repeated"]
    for row in result["categories"].values():
        assert max(e for v in row["control_absolute_errors"].values() for e in v.values()) <= 1e-10
    summary = {"selection": selection, "complement": recomputed,
               "stage_budgets": {"complement": complement["budget"], "family": family["budget"]},
               "source_checks": {"complement": complement["receipt"]["source_checks"], "family": family["receipt"]["source_checks"]},
               "mask_reference_preserved": baseline["result"]["masks_preserved"],
               "scope": "Reused-development global model selection; seed public confirmation and full export remain separate gates"}
    (ROOT / "reports/studies/modal/composition-family-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    lines = ["# Global composition and tail-cap selection", "",
             "07 December2026, Asia/Saigon. All1084 public originals have been reused for development. "
             "The selected score is not an independent generalization estimate.", "",
             "**Selected globally: additive PCA-current plus mining-tail, mining clip10.** "
             "Native float16 macro AU-PRO@0.05 is0.688688 versus current0.639820. "
             "All eight categories improve; the minimum category gain is0.000971. "
             "Masks, teacher and fitted weights are unchanged. Deployment seed remains0.", "",
             "| operation | mining cap | macro AU-PRO | eligible |",
             "|---|---:|---:|---|",
             f"| max (R56) | 3 | {complement['result']['gates']['current']['means']['all']['candidate']:.6f} | True |"]
    for name, recipe in cfg["variants"].items():
        r = selection["choices"][name]
        lines.append(f"| {recipe['operation']} | {recipe['tail_clip']} | {r['gates']['current']['means']['all']['candidate']:.6f} | {r['passed']} |")
    lines += ["", "| category | current | mining-tail clip3 | max clip3 | selected sum clip10 | selected delta |",
              "|---|---:|---:|---:|---:|---:|"]
    for cat, row in result["categories"].items():
        m = row["aupro_005"]
        lines.append(f"| {cat} | {m['current']['all']:.6f} | {m['mining_tail']['all']:.6f} | {m['max3']['all']:.6f} | "
                     f"{m['add10_f16']['all']:.6f} | {m['add10_f16']['all'] - m['current']['all']:+.6f} |")
    chosen = selection["choices"]["add10"]
    lines += ["", "| selected contrast | macro delta | regular delta | shift delta | worst category |",
              "|---|---:|---:|---:|---:|"]
    for name, gate in chosen["gates"].items():
        d = gate["macro_deltas"]
        lines.append(f"| {name} | {d['all']:+.6f} | {d['regular']:+.6f} | {d['shift']:+.6f} | {min(gate['per_category_deltas'].values()):+.6f} |")
    lines += ["", f"Selected maximum float16/float32 metric error: {chosen['quantization_max_absolute_metric_error']:.8f}. "
              "All72 current/mining/PCA control metrics replay to1e-10. Max3 control values are SHA-bound to the closed R56 result.", "",
              "The additive operation contributes more than the larger clip in this finite family: "
              "sum3 minus max3 is+0.009321, while sum10 minus sum3 is+0.001718. "
              "This supports retaining corroborating supplier evidence. It does not establish mask F1 improvement. "
              "The earlier replacement-only formula still fails its walnuts safeguard and remains recorded.", "",
              "One global recipe was chosen by a rule committed before this family ran: pass every contrast, then highest macro; "
              "fixed tie order and validated max3 fallback. No category or seed selection. "
              "Public reuse creates selection optimism; subsequent seed replication tests initialization stability, "
              "and the user's future server evaluation is the unseen-data check.", "",
              "![Global composition comparison](figures/composition-family.png)", "",
              "Both apps are stopped and source-audited. Worker active estimates: "
              f"R56 {sum(complement['budget']['measured_active_usd'].values()):.6f} USD against cap1.25; "
              f"family {sum(family['budget']['measured_active_usd'].values()):.6f} USD against cap1.00. "
              "These estimates exclude controllers, startup, storage and egress; cumulative meters are not per-study invoices.", "",
              "[Protocol and full-export conditions](../docs/24-research-to-submission.md). "
              "Round19 confirmation v2 freezes sum10 before either new seed opens public RGB/GT. "
              "The archive is not ready until confirmation, mask-bank recovery and the full shadow export checks pass.", ""]
    (ROOT / "reports/46-global-composition-family.md").write_text("\n".join(lines), encoding="utf-8")
    render(result)
    print(json.dumps({"winner": result["winner"], "selected_recipe": result["selected_recipe"],
                      "macro_aupro": chosen["gates"]["current"]["means"]["all"]["candidate"], "all_gates_recomputed": True}))


def render(result):
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats, rows = list(result["categories"]), result["categories"]
    x = np.arange(len(cats))
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained")
    for name, offset, color, label in (("current", -.27, "#8a9395", "Current"), ("mining_tail", -.09, "#8cc4de", "Mining-tail clip3"),
                                       ("max3", .09, "#dc9d48", "Max clip3"), ("add10_f16", .27, "#24754f", "Selected sum clip10")):
        axes[0].bar(x + offset, [rows[c]["aupro_005"][name]["all"] for c in cats], .17, label=label, color=color)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("AU-PRO@0.05")
    axes[0].legend(ncol=2, loc="lower right", fontsize=8)
    for subset, offset, color in (("all", -.23, "#24754f"), ("regular", 0, "#2777ac"), ("shift", .23, "#b16a27")):
        delta = [rows[c]["aupro_005"]["add10_f16"][subset] - rows[c]["aupro_005"]["current"][subset] for c in cats]
        axes[1].bar(x + offset, delta, .22, label=subset, color=color)
    axes[1].axhline(0, color="black", linewidth=.7)
    axes[1].set_ylabel("Selected minus current")
    axes[1].legend(ncol=3, loc="upper right", fontsize=8)
    for ax in axes:
        ax.set_xticks(x, cats, rotation=15)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Global composition selection on reused development data")
    fig.savefig(ROOT / "reports/figures/composition-family.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
