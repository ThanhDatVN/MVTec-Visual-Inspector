"""Cross-check finalized role, selection, artifact, control and budget receipts for R32/R33."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path

from modal_pca_native_fusion_report import decision

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    summary = load(STUDIES / "round8-summary.json")
    folder = STUDIES / "round8-reconstruction"
    launch = load(folder / "launch.json")
    payload, cfg = launch["payload"], launch["payload"]["contract"]
    checks = {}
    for name, stage in (("smoke", summary["smoke"]), ("training", summary["training"])):
        receipt = stage["receipt"]
        assert all(receipt["source_checks"].values())
        assert receipt["apps"] and all(int(a["tasks"]) == 0 for a in receipt["apps"])
        assert not stage["unresolved_started_reservations"]
        assert receipt["held_reservations_usd"] <= receipt["cap_usd"]
        checks[name] = {"source_checks_passed": len(receipt["source_checks"]),
                        "zero_tasks": True, "unstarted_slots": len(stage["known_unstarted_slots"]),
                        "unresolved_started_reservations": 0}
    assert all(hashlib.sha256((ROOT / "scripts" / n).read_bytes()).hexdigest() == h for n, h in payload["sources"].items())
    assert not subprocess.check_output(["git", "diff", "d1d0b76", "--", "src", "configs/recipes", "scripts/modal_baseline.py"], cwd=ROOT)
    smoke = summary["smoke"]["smoke"]
    assert smoke["passed"] and smoke["weights_discarded"] and smoke["test_images_opened"] == 0
    assert smoke["fixture"]["linear_dense_relative_error"] <= 1e-10
    assert smoke["fixture"]["remote_gradients"]["pointwise"] == 0
    assert smoke["fixture"]["remote_gradients"]["contextual"] > 0
    fit_checks = {}
    for cat in cfg["categories"]:
        roles = payload["roles"][cat]
        assert [len(roles[k]) for k in ("fit", "selection", "audit")] == [48, 8, 8]
        flat = [n for k in ("fit", "selection", "audit") for n in roles[k]]
        assert flat == payload["normal_ids"][cat] and len(set(flat)) == 64
        assert not set(flat) & set(payload["normal_order"][cat])
        entries = {r["id"]: r for r in payload["manifests"][cat]["entries"]}
        assert all(entries[n]["label"] == 0 and entries[n]["split"] == "train" for n in flat)
        path = folder / cat / "fit-receipt.json"
        if not path.exists():
            fit_checks[cat] = {"completed_fit_receipt": False}
            continue
        fit = load(path)
        assert fit["roles"] == roles and fit["optimizer_steps_per_head"] == 500
        assert fit["audit_opened_after_weight_lock"] and fit["teacher_frozen"]
        assert fit["test_images_opened"] == fit["validation_images_opened"] == 0
        assert [r["id"] for r in fit["audit_records"]] == roles["audit"]
        assert len(set(fit["parameter_counts"].values())) == 1
        assert set(fit["fit_full_frame_exposure_counts"]) == set(roles["fit"])
        exposure = list(fit["fit_full_frame_exposure_counts"].values())
        assert sum(exposure) == 500 and min(exposure) == 10 and max(exposure) == 11
        assert [r["step"] for r in fit["history"]] == [100, 200, 300, 400, 500]
        for arm in cfg["arms"]:
            selected = min(fit["history"], key=lambda r: r["selection_loss"][arm])
            assert fit["selected_step"][arm] == selected["step"]
            assert fit["selected_loss"][arm] == selected["selection_loss"][arm]
            audit = fit["audit"][arm]
            assert len(audit["losses"]) == len(audit["prediction_teacher_spatial_std_ratios"]) == 8
            ratio = min(sum(v[i] for v in audit["prediction_teacher_spatial_std_ratios"]) / 8 for i in range(2))
            assert ratio == fit["checks"][arm]["minimum_group_mean_audit_spatial_std_ratio"]
            assert math.isclose(sum(audit["losses"]) / 8, fit["checks"][arm]["mean_audit_loss"], rel_tol=0, abs_tol=1e-15)
        fit_checks[cat] = {"completed_fit_receipt": True, "original_roles_disjoint": True,
                           "selection_minimum_recomputed": True, "audit_originals_after_lock": True,
                           "full_frame_fit_exposure_min_max": [min(exposure), max(exposure)],
                           "normal_fit_gate_passed": fit["passed"]}
        path = folder / cat / "normal.json"
        if path.exists():
            normal = load(path)
            assert normal["weights_sha256"] == fit["sha256"]
            assert [r["id"] for r in normal["records"]] == payload["normal_order"][cat]
            assert all(r["label"] == 0 for r in normal["records"])
            fit_checks[cat]["calibration_passed"] = normal["passed"]
    result = summary["training"]["result"] or {}
    public_checks = {"public_evaluated": result.get("public_evaluated", False)}
    if public_checks["public_evaluated"]:
        max_pca_error, max_map_replay = 0.0, 0.0
        for cat in cfg["categories"]:
            fit = load(folder / cat / "fit-receipt.json")
            normal = load(folder / cat / "normal.json")
            inference = load(folder / cat / "inference.json")
            assert fit["passed"] and normal["passed"]
            assert inference["weights_sha256"] == fit["sha256"]
            assert [r["id"] for r in inference["records"]] == payload["public_order"][cat]
            assert max(normal["pca_normal_p95_relative_errors"]) <= 1e-6
            assert len(inference["frozen_normal_map_replay"]) == 2
            assert all(max(r["relative_rms"].values()) <= 1e-5 for r in inference["frozen_normal_map_replay"])
            max_map_replay = max(max_map_replay, max(max(r["relative_rms"].values()) for r in inference["frozen_normal_map_replay"]))
            for subset in ("all", "regular", "shift"):
                expected = payload["pca_reference"]["categories"][cat]["expected_pca_aupro_005"][subset]
                assert abs(result["categories"][cat]["aupro_005"]["pca"][subset] - expected) <= 1e-10
                max_pca_error = max(max_pca_error, abs(result["categories"][cat]["aupro_005"]["pca"][subset] - expected))
        pairs = {c: {"control": r["aupro_005"]["pointwise"], "candidate": r["aupro_005"]["contextual"]} for c, r in result["categories"].items()}
        assert decision({"replay_passed": True, "categories": pairs}, cfg) == result["primary_gate"]
        pairs = {c: {"control": r["aupro_005"]["pca"], "candidate": r["aupro_005"]["contextual"]} for c, r in result["categories"].items()}
        assert decision({"replay_passed": True, "categories": pairs}, {**cfg, "decision": cfg["anchor_decision"]}) == result["pca_anchor_gate"]
        public_checks.update(frozen_weight_ids_and_maps_replay=True, pca_all_regular_shift_replay=True,
                             primary_and_anchor_decisions_recomputed=True,
                             maximum_normal_map_replay_rms=max_map_replay, maximum_pca_metric_replay_error=max_pca_error)
    audit = {"checks": checks, "fit_checks": fit_checks, "public_checks": public_checks,
             "registered_sources_unchanged": True, "production_diff_from_d1d0b76_empty": True,
             "baseline_sha256": hashlib.sha256((ROOT / "scripts/modal_baseline.py").read_bytes()).hexdigest(),
             "scope": "Cross-artifact metadata and cloud numerical receipts; no local Torch, private upload or rank claim"}
    (STUDIES / "round8-validation.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
