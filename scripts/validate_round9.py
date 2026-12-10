"""Cross-artifact identities, numerical probes, frozen controls and decisions for R34/R35."""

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


def main():
    summary = load(STUDIES / "round9-summary.json")
    checks = {}
    for name, stage in summary["studies"].items():
        receipt = stage["receipt"]
        assert all(receipt["source_checks"].values())
        assert receipt["apps"] and all(int(a["tasks"]) == 0 for a in receipt["apps"])
        assert not stage["unresolved_started_reservations"]
        assert receipt["held_reservations_usd"] <= receipt["cap_usd"]
        payload = load(STUDIES / name / "launch.json")["payload"]
        assert all(hashlib.sha256((ROOT / "scripts" / n).read_bytes()).hexdigest() == h for n, h in payload["sources"].items())
        checks[name] = {"source_checks": len(receipt["source_checks"]), "zero_tasks": True,
                        "unstarted_slots": len(stage["known_unstarted_slots"]), "unresolved_started": 0}
    folder = STUDIES / "round9-layer-controls"
    payload = load(folder / "launch.json")["payload"]
    cfg = payload["contract"]
    smoke = load(folder / "smoke.json")
    assert smoke["passed"] and not smoke["optimization_activated_in_main_pca"]
    numerical = {}
    for cat in cfg["categories"]:
        probe = smoke["categories"][cat]
        assert max(probe["anchor_relative_rms"]) == 0
        assert all(probe["group_bit_equal"].values())
        assert all(v == 0 for p in probe["parity"].values() for v in p.values())
        fit = load(folder / cat / "fit-receipt.json")
        normal = load(folder / cat / "normal.json")
        inference = load(folder / cat / "inference.json")
        assert fit["fit_ids"] == payload["fit_ids"][cat] == payload["normal_ids"][cat][:48]
        assert len(fit["fit_ids"]) == len(set(fit["fit_ids"])) == 48
        assert not set(fit["fit_ids"]) & set(payload["normal_order"][cat])
        assert fit["backend"] == normal["backend"] == inference["backend"] == smoke["backend"]
        assert len({c["normal_tokens"] for rows in fit["checks"].values() for c in rows}) == 1
        assert normal["passed"] and max(normal["anchor_scale_relative_errors"]) == 0
        assert [r["id"] for r in normal["records"]] == payload["normal_order"][cat]
        assert [r["id"] for r in inference["records"]] == payload["public_order"][cat]
        assert len(inference["frozen_normal_map_replay"]) == 2
        replay_max = max(v for r in inference["frozen_normal_map_replay"] for v in r["relative_rms"].values())
        assert replay_max == 0
        old = load(STUDIES / "round9-replay" / cat / "replay.json")
        assert max(v for r in old["metric_replay_errors"].values() for v in r.values()) == 0
        row = summary["studies"]["round9-layer-controls"]["result"]["categories"][cat]
        for subset in ("all", "regular", "shift"):
            assert row["aupro_005"]["anchor64_s0"][subset] == payload["pca_reference"]["categories"][cat]["expected_pca_aupro_005"][subset]
        for old_arm, arm in (("pca", "anchor64_s0"), ("pointwise", "pointwise"), ("contextual", "contextual")):
            assert row["diagnostics"][arm] == old["diagnostics"][old_arm]
        exposure = row["geometry_exposure"]["groups"]["all"]
        assert sum(exposure["background_distance_bands_le4_le16_le64_over64"]) == exposure["background_pixels"]
        for d in row["diagnostics"].values():
            a = d["anomalous_all"]
            assert a["background_pixels"] == exposure["background_pixels"]
            assert a["gt_pixels"] == exposure["gt_pixels"]
            assert sum(a["fp_distance_bands_le4_le16_le64_over64"]) == a["fp"]
        numerical[cat] = {"same48_originals": True, "normal_scale_and_map_replay_max_error": 0,
                           "frozen_r33_metrics_and_diagnostics_replay_exact": True, "geometry_exposure_consistent": True}
    for name in ("round9-layer-controls", "round9-fixed-mean"):
        if name not in summary["studies"]:
            continue
        stage = summary["studies"][name]
        result = stage["result"]
        p = load(STUDIES / name / "launch.json")["payload"]
        c = p["contract"]
        candidate, control = ("mean", "late48_s4") if name.endswith("mean") else ("group48_s4", "late48_s4")
        pairs = {cat: {"control": r["aupro_005"][control], "candidate": r["aupro_005"][candidate]} for cat, r in result["categories"].items()}
        assert decision({"replay_passed": True, "categories": pairs}, c) == result["primary_gate"]
        pairs = {cat: {"control": r["aupro_005"]["anchor64_s0"], "candidate": r["aupro_005"][candidate]} for cat, r in result["categories"].items()}
        assert decision({"replay_passed": True, "categories": pairs}, {**c, "decision": c["anchor_decision"]}) == result["pca_anchor_gate"]
        if name.endswith("mean"):
            for cat, r in result["categories"].items():
                assert max(v for row in r["control_replay_errors"].values() for v in row.values()) == 0
                assert not r["new_teacher_inference"]
                normal = load(STUDIES / name / cat / "normal.json")
                assert normal["test_images_opened"] == 0 and normal["normal_ids"] == p["normal_order"][cat]
    assert not subprocess.check_output(["git", "diff", "6108496", "--", "src", "configs/recipes", "scripts/modal_baseline.py"], cwd=ROOT)
    result = {"receipt_checks": checks, "numerical_checks": numerical, "decisions_recomputed": True,
              "production_diff_from_6108496_empty": True, "baseline_sha256": hashlib.sha256((ROOT / "scripts/modal_baseline.py").read_bytes()).hexdigest(),
              "scope": "Cloud numerical receipts and cross-artifact checks, no local Torch or private/rank claim"}
    (STUDIES / "round9-validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
