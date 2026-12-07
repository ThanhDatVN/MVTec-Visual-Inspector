"""Report the closed native family without changing its registered quality decisions."""
from __future__ import annotations

import json
from pathlib import Path

from inspector.utils.hashing import hash_file

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    folder = STUDIES / "round71-public-completion"
    result = read(folder / "local-candidates.json")
    cfg = read(ROOT / "configs/experiments/modal/round66-matched-native-v1.json")
    addition = read(STUDIES / "round73-additive-native/result.json")
    assert result["passed"] and not result["pilot_winner"] and not addition["eligible_pilot"]
    assert result["evaluation_route"]["every_native_storage_conversion_asserted_exact"]
    assert result["pinned"]["evaluator"] == hash_file(ROOT / "scripts/research_native_ablation.py")
    assert result["pinned"]["metric"] == hash_file(ROOT / "scripts/research_paired_aupro.py")
    assert read(folder / "closeout.json")["visible_active_mvi_tasks"] == 0
    assert read(folder / "local-pack-readback.json")["members_verified"] == 265
    rows = []
    for arm, values in result["choices"].items():
        component, utility = (values["gates"][k] for k in ("component", "utility"))
        rows.append({"arm": arm, "component_macro_delta": component["macro_deltas"]["all"],
                     "component_worst_category_delta": min(component["per_category_deltas"].values()),
                     "utility_macro": values["macro_utility_f16"], "utility_macro_delta": utility["macro_deltas"]["all"],
                     "utility_worst_category_delta": min(utility["per_category_deltas"].values()),
                     "eligible_pilot": values["eligible_pilot"], "quantization_error": values["quantization_error"],
                     "all_gates": {name: gate["passes_fusion_pilot"] for name, gate in values["gates"].items()}})
    summary = {"passed": True, "study": "round71-public-completion", "public_originals": 264, "rows": rows,
               "incumbent_macro": result["choices"]["directed"]["gates"]["utility"]["means"]["all"]["control"],
               "pilot_winner": None, "additive_status": addition["status"], "private_eligible": False,
               "source_sha256": {"candidate_result": hash_file(folder / "local-candidates.json"),
                                  "additive_result": hash_file(STUDIES / "round73-additive-native/result.json"),
                                  "family_config": hash_file(ROOT / "configs/experiments/modal/round66-matched-native-v1.json")},
               "legacy_raw_metric_max_error": max(result["legacy_h100_raw_errors"].values()),
               "maximum_quantization_error": max(r["quantization_error"] for r in rows),
               "quality_gate_unchanged": True, "private_quality_evaluated": False}
    (STUDIES / "matched-native-family-summary.json").write_bytes((json.dumps(summary, indent=2)+"\n").encode())
    lines = ["# Family native có đối chứng: chưa có ứng viên đạt đủ gate", "", "08/12/2026, Asia/Saigon.", "",
             "R66/R68/R70/R71 hoàn tất cùng family tám scorer trên264 public originals của sheet_metal/wallplugs. Đây là development đã dùng nhiều lần. Toàn bộ normal gates đã qua; incumbent replay chính xác, raw H100 metric sai khác tối đa"+f"{summary['legacy_raw_metric_max_error']:.3g}"+" so nguồn H100 cũ, dưới0,003. Mỗi native storage conversion được xác nhận không mất giá trị. Sai khácF32/F16 tối đa"+f"{summary['maximum_quantization_error']:.3g}"+". Không có ứng viên được chọn.", "",
             "| Scorer | Delta component macro | Component giảm nhiều nhất | Utility macro | Delta utility | Utility giảm nhiều nhất | Đạt pilot |", "|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['component_macro_delta']:+.6f} | {r['component_worst_category_delta']:+.6f} | {r['utility_macro']:.6f} | {r['utility_macro_delta']:+.6f} | {r['utility_worst_category_delta']:+.6f} | Không |")
    lines += ["", f"Incumbent ungated hai nhóm: {summary['incumbent_macro']:.9f}. Gate component yêu cầu macro≥+{cfg['component_decision']['macro_aupro_delta_min']}, utility≥+{cfg['primary_decision']['macro_aupro_delta_min']}; cả hai giữ worst-category≥-0,01 và regular/shift macro không giảm. Những con số này không phải macro của toàn bộ8 nhóm.", "",
              "Khử nuisance ở cùng rank chỉ tăng component0,000261. Debiased-EV99 tăng0,003809, nhưng raw tăng rank tương ứng đã tăng0,003569; phần hơn đối chứng chỉ0,000240. Vì vậy bằng chứng hiện tại không ủng hộ gán gain EV99 cho debias. Local debiased cải thiện0,008829 so local raw, nhưng vẫn kém global debiased cùng rank0,014229. Một đối chứng con thắng chưa đủ xác nhận toàn phương pháp.", "",
              "Directed ridge33→17 thắng self17→17 component0,149246 và global raw0,053693 ở macro. Tuy nhiên wallplugs giảm0,016092 component và0,012999 utility; utility wall regular/shift cùng giảm. Dù utility macro tăng0,005016, worst-category safeguard thất bại nên không mở full-eight. Đây là regression chất lượng, khác với các timeout thực thi trước đó.", "",
              "Proxy synthetic của R65 từng nghiêng về self hơn directed, trong khi public cho thứ tự ngược rõ rệt. Probe trên vài checkerboard không thay thế phép đo chất lượng trên real defects; R74 vì thế báo synthetic riêng và không dùng nó để chọn architecture.", "",
              "R73 đã đăng ký trước khi mở metrics, chỉ cho phép một supplier qua component/matched gates tham gia phép cộng giữ PCA. Không supplier nào đủ điều kiện, nên nhánh additive dừng trước scoring; không nới gate để thử riêng directed sau khi thấy macro tăng. Bản thử ungated đủ8 nhóm/seed tiếp tục là lựa chọn đã xác nhận.", "",
              "R74 kiểm riêng decoder mining phi tuyến với cùng48/8/8 normal roles và cùng6,84M parameters cho self/direct. Normal-only pass mới được đăng ký public quality pilot; profile không cấp private eligibility.", "",
              "R66 wall normal vượt timeout sau fit; R68 dùng lại weights, qua normals và metal public nhưng wall chạm soft deadline. R70 chuyển đúng bundle1,321GB đã SHA-index sang account4. R71 hoàn tất150 wall public trong365,91 giây worker, giữ nguyên mọi numerical/quality gate. CPU pack và scoped local readback kiểm265 members. App đã dừng, meter account4 lúc đóng23,88340592 USD; worker-active estimate0,530892 USD không phải invoice. Các failed envelopes cũ được giữ riêng.", "",
              "[Protocol](../docs/27-matched-native-ablation.md), [kết quả R71](studies/modal/round71-public-completion/local-candidates.json), [R73](studies/modal/round73-additive-native/result.json), [normal-only R74](../docs/29-directed-mining-normal.md).", ""]
    (ROOT / "reports/56-matched-native-family.md").write_bytes("\n".join(lines).encode())
    print(json.dumps({"pilot_winner": None, "additive_opened": False, "public_originals": 264, "report": "reports/56-matched-native-family.md"}))


if __name__ == "__main__":
    main()
