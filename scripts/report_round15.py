"""Close out and independently validate the cached normal-tail factorial."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
from datetime import datetime, timezone

from modal_tail_calibration import ARMS, SUBSETS, factorial_gates
from report_round11 import ROOT, STUDIES, closed, load

STUDY = "round15-tail-calibration"


def closeout():
    import modal

    folder = STUDIES / STUDY
    final = load(folder / "final-billing-and-apps.json")
    if os.environ.get("MVI_MODAL_ACCOUNT") != "3":
        raise ValueError("use modal_env account3")
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    visible = [a for a in apps if a["description"].startswith("mvi-")]
    if info["app_id"] != app_id or info["lifecycle"]["state"] != "stopped" or any(int(a["tasks"]) for a in visible):
        raise ValueError("owned app not stopped or MVI tasks remain")
    billing = dataclasses.asdict(modal.Workspace.from_context().billing.summary())
    if float(billing["metered_cost"]) + 2 > 25:
        raise ValueError("account reserve breached")
    out = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": 3, "study": STUDY,
           "owned_app_info": info, "visible_mvi_apps": visible, "visible_active_mvi_tasks": 0, "billing": billing,
           "main_cap_usd": 25, "legacy_and_overhead_reserve_usd": 2,
           "scope": "Workspace cumulative meter; worker-active estimates exclude controller/build/storage/egress."}
    (folder / "closeout.json").write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps({"state": "stopped", "active_mvi_tasks": 0, "gross_usd": str(billing["metered_cost"])}))


def validate():
    import numpy as np

    stage, payload = closed(STUDY)
    folder, cfg, result = STUDIES / STUDY, payload["contract"], stage["result"]
    if stage["unresolved_started_reservations"]:
        raise ValueError("started worker missing receipt")
    checks = {}
    for cat in cfg["categories"]:
        normal_path = folder / cat / "normal.json"
        if not normal_path.exists():
            assert not result, "completed quality result requires both normal receipts"
            continue
        normal = load(normal_path)
        assert normal["passed"] and normal["normal_ids"] == payload["normal_order"][cat]
        assert normal["public_arrays_opened"] == normal["public_gt_opened"] == 0
        for name in ("pca", "mining"):
            q = normal[name]
            assert np.isfinite([q["q95"], q["q99"], q["width"]]).all()
            assert q["q99"] > q["q95"] > 0 and q["width"] == q["q99"] - q["q95"]
            assert q["source_split"] == "validation" and q["bins"] == 65536 and not q["image_fpr_claim"]
            assert q["originals"] == len(normal["normal_ids"])
            assert abs(q["q95"] - 1) <= cfg["normal_gate"]["q95_absolute_error_from_one_max"]
        checks[cat] = {name: normal[name] for name in ("pca", "mining")}
        if result:
            replay, scored = [load(folder / cat / n) for n in ("replay.json", "evaluation.json")]
            assert replay["passed"] and not replay["tail_arms_scored"] and scored["tail_arms_scored"]
            assert scored == result["categories"][cat]
            for data in (replay, scored):
                assert data["public_ids"] == payload["public_order"][cat] and data["images"] == len(data["public_ids"])
                assert max(v for r in data["absolute_errors"].values() for v in r.values()) <= 1e-10
                for name, target in (("pca_current", payload["expected_f7"]), ("mining_current", payload["expected_mining_f7"])):
                    assert all(abs(data["aupro_005"][name][s] - target[cat][s]) <= 1e-10 for s in SUBSETS)
                assert not data["new_teacher_inference"] and not data["new_masks_scored"] and data["public_rgb_opened"] == 0
    if result:
        verdict = factorial_gates(result["categories"], cfg, normal_passed=True, replay_passed=True)
        assert all(result[k] == v for k, v in verdict.items())
        assert not result["production_promotion"] and not result["private_submission"]
    summary = {"stage": stage, "normal_checks": checks, "quality_gates_recomputed": bool(result),
               "scope": "Two reused development categories; no new masks/private/top100 result"}
    (STUDIES / "round15-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"root": stage["receipt"]["root_call"], "worker_active_usd": stage["budget"]["measured_active_usd"],
                      "quality_gates_recomputed": bool(result)}))
    if result:
        render(result)
    write_report(stage, payload, checks)


def write_report(stage, payload, checks):
    """Generate the experiment report from closed receipts, including failed runs."""
    cfg, result = payload["contract"], stage["result"]
    budget = stage["budget"]
    lines = ["# R48: supplier và normal-tail calibration", "",
             "Ngày 06/12/2026, Asia/Saigon. Hai category development đã dùng lại; không phải xác nhận private/category mới.", ""]
    if result:
        lines += [f"**Primary {'PASS' if result['passed'] else 'FAIL'}** theo ba đối chiếu đã đăng ký trước execution. "
                  "Tất cả điểm dưới đây là AU-PRO@0,05 ở native resolution, không phải SegF1/ClassF1.", ""]
        primary = result["gates"]["primary"]
        lines += [f"Macro F7 cũ **{primary['means']['all']['control']:.6f}** → mining-tail **{primary['means']['all']['candidate']:.6f}**, "
                  f"delta **{primary['macro_deltas']['all']:+.6f}**. "
                  "Mining-tail cũng được kiểm với mining-current và PCA-tail, không chỉ đối chứng F7 cũ.", ""]
    else:
        lines += ["**Execution dừng trước kết quả quality hoàn chỉnh**; không suy ra accuracy từ normal/replay gate.", "",
                  f"Trạng thái root: `{stage['receipt']['root_call']}`.", ""]
    lines += ["## Thiết kế và bằng chứng kiểm soát", "",
              "[Protocol](../docs/23-calibration-and-category-expansion.md) khóa supplier PCA/mining x mapping current/tail. "
              "PCA là anchor64_s0 R34; mining là mean_hm seed0 R42, đã cố định trước các seed mới. "
              "Giữ B≥1, weight0,1, clip3, cùng ID/order/native GT/SHA và sampler2M negatives/seed0/512 thresholds của R47.", "",
              "Current giữ nguyên float32 arithmetic s-1 trong đơn vị P95 lịch sử. Tail dùng "
              "(s-q95)/(q99-q95), fit riêng supplier trên cùng validation/good originals, native histogram65.536 bins/upper-edge. "
              "Không có teacher inference, optimizer, public RGB decode hoặc mask mới.", "",
              f"Protocol commit `{payload['protocol_commit'][:7]}` có trước launch. "
              "Cả hai normal gates phải qua trước public; cả hai current F7 ở cả hai category phải replay trước tail scoring. "
              "Local validator tính lại gate và kiểm source/ledger/owned-app closeout.", "",
              "## Normal-only calibration", "",
              "| Category | Supplier | Số original | Native pixels | q95 | q99 | q99-q95 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for cat, row in checks.items():
        for name, q in row.items():
            lines.append(f"| {cat} | {name} | {q['originals']} | {q['native_pixels']} | {q['q95']:.9f} | {q['q99']:.9f} | {q['width']:.9f} |")
    lines += ["", "q95 gần1 kiểm việc khôi phục đơn vị score cũ. Tail width khác nhau xác nhận hai supplier có scale khác, "
              "không tự chứng minh đó là nguyên nhân duy nhất của F7 regression. Đây là thống kê pixel normal, không cam kết image-FPR1%.", ""]
    if result:
        rows = result["categories"]
        lines += ["## Kết quả factorial", "",
                  "| Category/subset | PCA current | Mining current | PCA tail | Mining tail, primary |",
                  "|---|---:|---:|---:|---:|"]
        for cat, row in rows.items():
            for subset in SUBSETS:
                lines.append("| " + cat + "/" + subset + " | " + " | ".join(f"{row['aupro_005'][n][subset]:.6f}" for n in ARMS) + " |")
        for subset in SUBSETS:
            lines.append("| Macro/" + subset + " | " + " | ".join(f"{sum(r['aupro_005'][n][subset] for r in rows.values()) / len(rows):.6f}" for n in ARMS) + " |")
        lines += ["", "| Đối chiếu mining-tail với | Delta macro all | Worst category | Delta regular | Delta shift | Gate |",
                  "|---|---:|---:|---:|---:|---|"]
        labels = {"primary": "PCA current, primary", "within_mining": "Mining current", "supplier_at_tail": "PCA tail"}
        for name, gate in result["gates"].items():
            delta = gate["macro_deltas"]
            lines.append(f"| {labels[name]} | {delta['all']:+.6f} | {min(gate['per_category_deltas'].values()):+.6f} | "
                         f"{delta['regular']:+.6f} | {delta['shift']:+.6f} | {'PASS' if gate['passes_fusion_pilot'] else 'FAIL'} |")
        errors = [v for r in rows.values() for e in r["absolute_errors"].values() for v in e.values()]
        lines += ["", f"Cả12 current-control metrics all/regular/shift replay với max absolute error **{max(errors):.3g}**; "
                  "current controls cũng được tính lại trong lượt scoring. Primary không đổi theo best arm.", "",
                  "Factorial interaction macro (diagnostic, không phải gate): " +
                  ", ".join(f"{s} {v:+.6f}" for s, v in result["factorial_interaction_macro"].items()) + ".", "",
                  "![R48 supplier và mapping](figures/round15-tail-calibration.png)", ""]
        if result["passed"]:
            lines += ["Trong policy và hai category này, chỉ đổi mapping normal-tail đã khôi phục được ích lợi của mining mà "
                      "không đổi weights, B-support hoặc boost cap. PCA-tail macro gần bằng PCA-current, trong khi mining-tail "
                      "tăng mạnh so mining-current: gain không chỉ là hiệu ứng scale chung cho mọi supplier. Đây là bằng chứng "
                      "về calibration của phép ghép đã khóa, chưa chứng minh xử lý được nuisance ánh sáng hoặc transfer ngoài tập này.", "",
                      "Không mọi ô subset đều thắng PCA-tail: wallplugs/regular mining-tail0,791116 thấp hơn PCA-tail0,793781. "
                      "Gate regular/shift được khóa ở macro; không đổi nó thành tuyên bố thắng từng category/subset. "
                      "Bonus-active support hầu như giữ nguyên vì cả hai q95 gần1; khác biệt chủ yếu nằm ở magnitude/clipping, "
                      "không phải mở thêm vùng B-support.", ""]
    active = budget["measured_active_usd"]
    gross = stage["closeout"]["billing"]["metered_cost"]
    lines += ["## Tài nguyên và trạng thái cuối", "",
              f"Account3, cap mới **{cfg['budget_usd']:.2f} USD**, held timeout reservations **{budget['held_reservations_usd']:.6f} USD**. "
              f"Worker-active estimate completed **{active['completed']:.6f} USD**, failed **{active['failed']:.6f} USD**. "
              "Không gồm controller/startup/build/storage/egress và không phải hóa đơn; không lấy hiệu meter làm phí study.", "",
              f"SDK gross cuối **{float(gross):.8f} USD**, giữ reserve2/main cap25. "
              "Owned app đã stopped,0 visible active MVI task,0 unresolved started reservation. "
              "Không sửa hoặc xóa ledger/gate cũ.", "",
              "Launch ban đầu bị auto-review chặn trước process vì thiếu xác nhận cụ thể cho billable Modal execution. "
              "Người dùng sau đó phê duyệt rõ CPU R48 tối đa0,50 USD; chỉ sau phê duyệt mới launch. "
              "Mã/config được tải lên workspace Modal đã dùng; cache/data vẫn ở private volume.", "",
              "## Kiểm thử và giới hạn", "",
              "494 CPU tests PASS (`pytest --ignore=tests/models -q`),75 checks liên quan calibration/seed/AU-PRO/thresholds PASS, "
              "Ruff mã mới PASS. Python cũ mất interpreter; runtime embedded chính thức được đặt trong artifacts bị Git bỏ qua, "
              "dùng lại packages hiện có. Toàn suite có5 model-module collection errors do Torch c10.dll/dependency trên máy này; "
              "không ghi CPU pass thành toàn suite/Torch pass. Production diff so e067270 được kiểm riêng.", "",
              "AU-PRO tăng chưa chứng minh operating point tốt hơn. Không có mask/F1/private/top100 gain mới; v6 production giữ nguyên, "
              "rice M02 vẫn FAIL và cache LR2/v6 chưa khôi phục. "
              "Mở rộng can→fabric→fruit_jelly→rice→vial→walnuts vẫn cần normal-only profile và contract/cap riêng; "
              "không chọn quantile/weight/seed lại từ các điểm này.", "",
              "[Result và gates](studies/modal/round15-tail-calibration/result.json), "
              "[validator summary](studies/modal/round15-summary.json), "
              "[budget ledger](studies/modal/round15-tail-calibration/budget-ledger.json).", ""]
    (ROOT / "reports/44-normal-tail-calibration.md").write_text("\n".join(lines), encoding="utf-8")


def render(result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    cats = tuple(result["categories"])
    fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
    x = np.arange(len(cats))
    for j, name in enumerate(ARMS):
        bars = ax.bar(x + (j - 1.5) * .19, [result["categories"][c]["aupro_005"][name]["all"] for c in cats], .19, label=name)
        ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
    ax.set_xticks(x, cats)
    ax.set_ylim(0, .9)
    ax.set_ylabel("Native AU-PRO@0.05")
    ax.set_title("R48 supplier x normal-tail mapping: " + ("PASS" if result["passed"] else "FAIL"))
    ax.legend(loc="lower left")
    fig.savefig(ROOT / "reports/figures/round15-tail-calibration.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closeout", action="store_true")
    args = parser.parse_args()
    closeout() if args.closeout else validate()
