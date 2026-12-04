"""Verify finalized B transfer and R36 paired F7 replay, then plot the actual gain."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from modal_pca_native_fusion_report import decision

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def closed(study):
    folder = STUDIES / study
    final, budget, launch = [load(folder / n) for n in ("final-billing-and-apps.json", "budget-ledger.json", "launch.json")]
    assert final["root_call"]["status"] in ("completed", "failed")
    assert all(final["source_checks"].values())
    assert all(int(a["tasks"]) == 0 for a in final["apps"])
    account = launch["payload"]["contract"]["account"]
    lifecycle = load(folder / "closeout.json" if study.endswith("diagnostic") else STUDIES / f"round10-account{account}-closeout.json")
    assert lifecycle["study"] == study and lifecycle["owned_app_info"]["app_id"] == final["shutdown"]["app_id"]
    assert lifecycle["owned_app_info"]["lifecycle"]["state"] == "stopped" and lifecycle["visible_active_mvi_tasks"] == 0
    assert budget["held_reservations_usd"] <= budget["cap_usd"]
    sources = {n: hashlib.sha256((ROOT / "scripts" / n).read_bytes()).hexdigest() == digest for n, digest in launch["payload"]["sources"].items()}
    assert all(sources.values())
    calls = load(folder / "calls.json")
    unstarted, unresolved = [], []
    for row in budget["reservations_without_attempt_receipt"]:
        stage = row["action"]
        target = unstarted if not (folder / "started" / (stage + ".json")).exists() and stage not in calls else unresolved
        target.append(row)
    assert not unresolved
    path = folder / "result.json"
    return {"result": load(path) if path.exists() else None, "root_call": final["root_call"], "budget": budget,
            "source_checks": sources, "known_unstarted_slots": unstarted, "unresolved_started_reservations": unresolved,
            "closeout": lifecycle, "result_sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None}


def main():
    export, fusion = closed("round10-b-export"), closed("round10-balanced-fusion")
    cfg = load(ROOT / "configs/experiments/modal/round10-balanced-fusion-v1.json")
    folder = STUDIES / "round10-balanced-fusion"
    payload = load(folder / "launch.json")["payload"]
    bridge = load(STUDIES / "round10-b-reference/transfer.json")
    assert bridge == payload["b_reference"]
    assert bridge["reference_sha256"] == hashlib.sha256((STUDIES / "round10-b-reference/reference.json").read_bytes()).hexdigest()
    assert bridge["reference"] == load(STUDIES / "round10-b-export/reference.json")
    assert export["result"]["passed"]
    controls = load(STUDIES / "round6-response/result.json")["categories"]
    current = load(STUDIES / "round9-layer-controls/launch.json")["payload"]
    for cat in cfg["categories"]:
        refs = bridge["reference"]["categories"][cat]
        assert refs["bit_exact_readback"]
        assert len(refs["records"]) == len(current["public_order"][cat])
        assert {r["id"] for r in refs["records"]} == set(current["public_order"][cat])
        assert [r["id"] for r in refs["records"]] == payload["public_order"][cat]
        assert payload["expected_f7"][cat] == controls[cat]["aupro_005"]["raw"]
    result = fusion["result"]
    support = {}
    if result:
        assert result["public_evaluated"] and not result["new_masks_scored"] and not result["production_promotion"]
        assert decision({"replay_passed": True, "categories": result["categories"]}, cfg) == result["primary_gate"]
        assert result["passed"] == result["primary_gate"]["passes_fusion_pilot"]
        for cat, row in result["categories"].items():
            replay = load(folder / cat / "replay.json")
            assert replay["passed"] and replay["mean_arrays_opened"] == 0 and max(replay["absolute_errors"].values()) <= 1e-10
            assert replay["aupro_005"] == row["control"]
            assert not row["new_teacher_inference"]
            records = load(folder / cat / "inference.json")["records"]
            assert [r["id"] for r in records] == payload["public_order"][cat]
            counts = row["support_diagnostic"]
            assert counts["boost_changed"] == counts["boost_increased"] + counts["boost_decreased"]
            support[cat] = {k + "_fraction": counts[k] / counts["quarter_pixels"] for k in
                            ("b_active", "anchor_boost_active", "mean_boost_active", "boost_changed", "boost_increased", "boost_decreased")}
            support[cat]["mean_absolute_boost_change"] = counts["boost_abs_change_sum"] / counts["quarter_pixels"]
    assert not subprocess.check_output(["git", "diff", "6108496", "--", "src", "configs/recipes", "scripts/modal_baseline.py"], cwd=ROOT)
    studies = {"round10-b-export": export, "round10-balanced-fusion": fusion}
    native = {}
    if (STUDIES / "round10-boost-diagnostic/final-billing-and-apps.json").exists():
        diagnostic = closed("round10-boost-diagnostic")
        studies["round10-boost-diagnostic"] = diagnostic
        assert diagnostic["result"]["passed"]
        geometry = load(STUDIES / "round9-layer-controls/result.json")["categories"]
        for cat, row in diagnostic["result"]["categories"].items():
            assert row["new_predictions"] == 0 and not row["new_metric_or_mask_gate"]
            records = load(folder / cat / "inference.json")["records"]
            assert row["images"] == len(records)
            exposure = geometry[cat]["geometry_exposure"]["groups"]["all"]
            assert row["groups"]["anomalous_all"]["gt"]["pixels"] == exposure["gt_pixels"]
            assert row["groups"]["anomalous_all"]["background"]["pixels"] == exposure["background_pixels"]
            native[cat] = {}
            for group, regions in row["groups"].items():
                native[cat][group] = {}
                for name, mass in regions.items():
                    assert mass["pixels"] == mass["increased_pixels"] + mass["decreased_pixels"] + mass["unchanged_pixels"]
                    assert abs(mass["mean_signed_change"] - mass["signed_change_sum"] / mass["pixels"]) < 1e-12
                    assert abs(mass["signed_change_sum"] - mass["positive_change_sum"] + mass["negative_change_magnitude_sum"]) < 1e-6
                    assert abs(mass["after_score_sum"] - mass["before_score_sum"] - mass["signed_change_sum"]) < 1e-5
                    if group.startswith("normal_"):
                        subset = group.removeprefix("normal_")
                        selected = [r for r in records if not r["label"] and (subset == "all" or
                                    ("regular" if r["id"].endswith("_regular.png") else "shift") == subset)]
                        assert mass["pixels"] == sum(r["native"][0] * r["native"][1] for r in selected)
                    native[cat][group][name] = {"mean_signed_change": mass["mean_signed_change"],
                                               "increased_fraction": mass["increased_pixels"] / mass["pixels"],
                                               "decreased_fraction": mass["decreased_pixels"] / mass["pixels"]}
                if "gt" in regions:
                    delta = regions["gt"]["mean_signed_change"] - regions["background"]["mean_signed_change"]
                    assert abs(delta - row["delta_mean_gt_minus_bg"][group]) < 1e-12
                    native[cat][group]["delta_mean_gt_minus_bg"] = delta
    summary = {"studies": studies, "support_diagnostic": support, "native_score_change_diagnostic": native,
               "f7_decision_recomputed": result is not None, "B_maps_transferred": export["result"]["maps"],
               "production_diff_from_6108496_empty": True,
               "scope": "Two reused development categories, single fixed policy. Worker active estimates exclude controller/startup/storage/egress. No private or rank claim."}
    (STUDIES / "round10-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if result:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        cats = cfg["categories"]
        component = load(STUDIES / "round9-fixed-mean/result.json")["categories"]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
        for ax, title, rows, before, after in ((axes[0], "PCA component only (R35)", component, "anchor64_s0", "mean"),
                                                (axes[1], "Actual F7 composition (R36)", result["categories"], "control", "candidate")):
            x = np.arange(len(cats))
            for j, arm in enumerate((before, after)):
                vals = [rows[c]["aupro_005"][arm]["all"] if "aupro_005" in rows[c] else rows[c][arm]["all"] for c in cats]
                bars = ax.bar(x + (j - .5) * .36, vals, .36, label="Before" if j == 0 else "Fixed mean")
                ax.bar_label(bars, fmt="%.4f", fontsize=9, padding=3)
            ax.set_xticks(x, cats)
            ax.set_ylim(0, .85)
            ax.set_ylabel("AU-PRO@0.05")
            ax.set_title(title)
            ax.legend(fontsize=9)
        fig.suptitle("Component gains require separate composition validation; reused development")
        for suffix in ("png", "svg"):
            path = ROOT / "reports/figures" / ("round10-balanced-fusion." + suffix)
            fig.savefig(path, dpi=170)
            if suffix == "svg":
                path.write_text("\n".join(s.rstrip() for s in path.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
        plt.close(fig)
    print(json.dumps({"passed": result["passed"] if result else None, "decision": result["primary_gate"] if result else None,
                      "support": support, "source_checks": {k: len(v["source_checks"]) for k, v in summary["studies"].items()}}))


if __name__ == "__main__":
    main()
