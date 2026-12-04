"""Summarize finalized local-subspace pilot and dual-output assembly evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(study):
    folder = STUDIES / study
    final = load(folder / "final-billing-and-apps.json")
    budget = load(folder / "budget-ledger.json")
    assert final["root_call"]["status"] in ("completed", "failed")
    assert all(final["source_checks"].values())
    assert final["apps"] and all(int(a["tasks"]) == 0 for a in final["apps"])
    result_path = folder / "result.json"
    result = load(result_path) if result_path.exists() else None
    receipt = {
        "root_call": final["root_call"],
        "apps": final["apps"],
        "source_checks": final["source_checks"],
        "cap_usd": budget["cap_usd"],
        "held_reservations_usd": budget["held_reservations_usd"],
        "measured_active_usd": budget["measured_active_usd"],
        "reservations_without_attempt_receipt": budget["reservations_without_attempt_receipt"],
        "billing_snapshot": final["billing"],
        "cost_scope": budget["scope"],
        "result_sha256": hashlib.sha256(result_path.read_bytes()).hexdigest() if result else None,
    }
    return result, receipt


def main():
    local, local_receipt = collect("round5-local")
    package, package_receipt = collect("round5-outputsplit")
    assert package and package["verification_passed"]
    assert all(
        r["exact_mask_replay"] and r["png_readback_exact"] and r["score_arrays_unchanged"]
        for r in package["categories"].values()
    )
    reference = load(STUDIES / "round3-eight/result.json")
    previous = {
        m: sum(r["masks"]["bounded"]["all"][m] for r in reference["categories"].values()) / 8
        for m in ("segf1", "classf1", "normal_image_fpr")
    }
    summary = {
        "scope": "Reused public development; R28 is deterministic assembly of previously scored outputs.",
        "R27": {"receipt": local_receipt},
        "R28": {
            "receipt": package_receipt,
            "macro_masks": package["macro_masks"],
            "previous_bounded_masks": previous,
            "mask_macro_deltas": {m: package["macro_masks"][m] - v for m, v in previous.items()},
            "macro_aupro_005_inherited": package["macro_aupro_005_inherited"],
            "bootstrap": package["bootstrap"],
            "images_packaged": sum(len(r["records"]) for r in package["categories"].values()),
            "verification_passed": True,
        },
    }
    if local:
        assert all(r["control_replay_passed"] for r in local["categories"].values())
        smoke = load(STUDIES / "round5-local/smoke.json")
        diagnostics = {}
        for cat in local["categories"]:
            folder = STUDIES / "round5-local" / cat
            fit, normal, inference = [
                load(folder / name)
                for name in ("fit-receipt.json", "normal.json", "inference.json")
            ]
            assert fit["backend"] == normal["backend"] == inference["backend"] == smoke["backend"]
            diagnostics[cat] = {
                "coverage": fit["original_image_coverage"],
                "checks": fit["checks"],
                "max_global_replay_rms_normal": normal["max_global_replay_rms"],
                "max_global_replay_rms_public": inference["max_global_replay_rms"],
                "peak_vram_gib": max(normal["peak_vram_gib"], inference["peak_vram_gib"]),
            }
        summary["R27"].update(
            primary_gate=local["primary_gate"],
            mask_macro_deltas=local["mask_macro_deltas"],
            passes_next_stage=local["passes_next_stage"],
            bootstrap=local["bootstrap"],
            diagnostics=diagnostics,
            category_aupro_005={c: r["aupro_005"] for c, r in local["categories"].items()},
        )
    (STUDIES / "round5-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), layout="constrained")
    if local:
        cats = list(local["categories"])
        x = np.arange(len(cats))
        for i, (arm, label) in enumerate(
            (("global", "Frozen global PCA"), ("local", "Joint K4 PCA"))
        ):
            values = [local["categories"][c]["aupro_005"][arm]["all"] for c in cats]
            bars = axes[0].bar(x + (i - 0.5) * 0.35, values, 0.35, label=label)
            axes[0].bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
        axes[0].set_xticks(x, cats)
        axes[0].set_ylim(0, 1)
        axes[0].set_ylabel("AU-PRO @ FPR 0.05")
        axes[0].legend(fontsize=8)
    else:
        axes[0].text(
            0.5,
            0.5,
            "Stopped before quality result\nSee source/normal-gate receipts",
            ha="center",
            va="center",
        )
        axes[0].set_axis_off()
    axes[0].set_title("R27: matched H100, two development categories")
    metrics = list(previous)
    x = np.arange(len(metrics))
    for i, (row, label) in enumerate(
        ((previous, "7B map + own mask"), (package["macro_masks"], "7B map + frozen B mask"))
    ):
        bars = axes[1].bar(x + (i - 0.5) * 0.35, [row[m] for m in metrics], 0.35, label=label)
        axes[1].bar_label(bars, fmt="%.4f", fontsize=8, padding=2)
    axes[1].set_xticks(x, ["SegF1", "ClassF1", "Normal-image FPR\n(lower is better)"])
    axes[1].set_ylim(0, 1.15)
    axes[1].legend(fontsize=8)
    axes[1].set_title("R28: eight-category assembly; scores unchanged")
    fig.suptitle("Public development evidence; no private submission")
    folder = ROOT / "reports/figures"
    for suffix in ("png", "svg"):
        path = folder / ("round5-local-outputsplit." + suffix)
        fig.savefig(path, dpi=170)
        if suffix == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text(encoding="utf-8").splitlines())
                + "\n",
                encoding="utf-8",
            )
    plt.close(fig)
    print(
        json.dumps(
            {
                "R27": summary["R27"].get("primary_gate", local_receipt["root_call"]),
                "R28": {
                    k: v for k, v in summary["R28"].items() if k not in ("receipt", "bootstrap")
                },
            }
        )
    )


if __name__ == "__main__":
    main()
