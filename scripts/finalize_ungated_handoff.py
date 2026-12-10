"""Write the manual-upload handoff only after cloud and complete local readback pass."""
from __future__ import annotations

import json
from pathlib import Path

from inspector.utils.hashing import hash_file

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    stage = STUDIES / "round72-ungated-finish"
    cloud = read(stage / "result.json")
    assert cloud["passed"] and cloud["official_checker_passed"] and cloud["archive_members_readback"]
    assert read(stage / "closeout.json")["visible_active_mvi_tasks"] == 0
    name = Path(cloud["archive"]["path"]).name
    folder = ROOT / "artifacts/submissions" / name.removesuffix(".tar.gz")
    local = read(folder / "local-readback.json")
    assert local["passed"] and local["local_archive_members_readback"] and local["render_provenance_verified"]
    assert local["archive_sha256"] == cloud["archive"]["sha256"] and local["archive_bytes"] == cloud["archive"]["bytes"]
    assert local["images"] == 4090 and local["files"] == 8180 and not local["web_submitted"]
    archive = folder / name
    assert archive.is_file() and archive.stat().st_size == local["archive_bytes"]
    archive_digest = hash_file(archive)
    assert archive_digest == local["archive_sha256"]
    qualification_path = STUDIES / "ungated-public-qualification.json"
    quality = read(qualification_path)
    assert quality["passed"] and quality["seed_confirmation_passed"] and quality["actual_native_public_passed"]
    assert hash_file(qualification_path) == cloud["public_quality_sha256"]
    assert read(STUDIES / "round71-public-completion/local-candidates.json")["pilot_winner"] is None
    assert not read(STUDIES / "round73-additive-native/result.json")["eligible_pilot"]
    assert read(STUDIES / "round75-directed-public/local-candidates.json")["pilot_winner"] is None
    assert read(STUDIES / "round78-spatial-diffusion/candidates.json")["seed0_winner"] is None
    notes = f"""BẢN NỘP THỬ UNGATED ĐÃ KIỂM TRA — 08/12/2026, Asia/Saigon

Chỉ nộp file:
{name}

Kích thước: {local['archive_bytes']:,} byte (17,12 GB).
SHA-256:
{local['archive_sha256']}

Mở https://benchmark.mvtec.com/ bằng tài khoản của bạn và chọn file .tar.gz
ở trên. Không cần giải nén hoặc nộp các file JSON/TXT đi kèm.
Chưa có lượt nộp web nào được thực hiện thay bạn.

Tên phương pháp gợi ý: MVI GlobalSum10 Ungated seed0

Mô tả tiếng Anh có thể dùng trong biểu mẫu:
Frozen global seed0 ungated additive fusion of DINOv3/native-CNN retrieval,
native DINOv3-7B PCA residuals and normal hard-mining reconstruction tails.
One composition is used across all eight categories. Original strong binary
masks are preserved independently. Models were fitted on normal training images;
the global composition was selected on reused public development data.
No private labels or private quality metrics were used for model selection.

Đã kiểm tra đủ4090 originals của hai split private,8180 native files,
TIFF float16 hữu hạn và PNG uint8 nhị phân0/255, đúng tên/kích thước gốc.
Checker MVTec, cloud/local per-member SHA, whole-archive SHA và render/input
lineage đều đạt. Các cải tiến thay thế sau đó chưa vượt đủ quality gates.

Public development macro AU-PRO@0.05:0,701666108681.
Seed1/2 confirmation:0,700741740188 /0,700743328620.
Đây là kết quả public đã dùng lại, chưa phải điểm private hoặc điểm web.

Các file đối chiếu: SHA256SUMS.txt, validation.json, render-provenance.json,
local-readback.json. Báo cáo: reports/55-ungated-trial-submission.md.
"""
    (folder / "HUONG-DAN-NOP.txt").write_bytes(notes.encode())
    checksums = [archive_digest+"  "+name]+[hash_file(folder / relative)+"  "+relative for relative in
                 ("validation.json", "render-provenance.json", "local-readback.json", "HUONG-DAN-NOP.txt")]
    (folder / "SHA256SUMS.txt").write_bytes(("\n".join(checksums)+"\n").encode())
    cleanup_path = folder / "download-cache-cleanup.json"
    cleanup = read(cleanup_path) if cleanup_path.exists() else None
    if cleanup:
        assert cleanup["passed"] and cleanup["archive_sha256_after"] == local["archive_sha256"]
    retention_path = folder / "download-cache-retention.json"
    retention = read(retention_path) if retention_path.exists() else None
    budgets = []
    for account in range(1, 6):
        snapshot_path = STUDIES / f"account-budget/account{account}-20261208.json"
        snapshot = read(snapshot_path)
        assert snapshot["active_owned_tasks"] == 0 and snapshot["user_account_limit_usd"] == 30
        budgets.append({"account": account, "metered_cost_usd": snapshot["billing"]["metered_cost"],
                        "captured_at_asia_saigon": snapshot["captured_at_asia_saigon"],
                        "active_owned_tasks": 0, "snapshot": snapshot_path.relative_to(ROOT).as_posix()})
    summary = {"ready": True, "archive": local, "selected_recipe": quality["selected_recipe"], "deployment_seed": 0,
               "qualification_sha256": hash_file(qualification_path), "manual_upload_only": True,
               "upload_notes_sha256": hash_file(folder / "HUONG-DAN-NOP.txt"), "cache_cleanup": cleanup,
               "cache_retention": retention, "account_meter_snapshots": budgets,
               "followup_families_closed_without_promotion": ["R66/R68/R71", "R73", "R74/R75", "R78"],
               "cpu_tests_passed": 598, "private_quality_evaluated": False, "web_submitted": False}
    (STUDIES / "ungated-native-submission-summary.json").write_bytes((json.dumps(summary, indent=2)+"\n").encode())
    relative_folder = "../artifacts/submissions/"+folder.name
    budget_rows = "\n".join(f"| {row['account']} | {float(row['metered_cost_usd']):.5f} | 0 |" for row in budgets)
    report = f"""# Bản nộp thử ungated sẵn sàng để nộp web

08/12/2026, Asia/Saigon. **READY** sau checker chính thức, kiểm từng member trên cloud/local, whole-archive SHA và render/input lineage. Người dùng nộp thủ công.

[Archive]({relative_folder}/{name}) — **{local['archive_bytes']:,} bytes**,17,12GB, được loại khỏi Git.

```text
{local['archive_sha256']}
```

[Hướng dẫn nộp]({relative_folder}/HUONG-DAN-NOP.txt), [checksums]({relative_folder}/SHA256SUMS.txt), [local readback]({relative_folder}/local-readback.json), [proof tổng hợp](studies/modal/ungated-native-submission-summary.json).

Đủ4090 originals ở8 nhóm, hai private splits,8180 native float16 TIFF/binary uint8 PNG. Không có RGB, GT, weights hoặc provenance sidecars bên trong archive. Mọi geometry, input SHA, map/mask SHA và tên file qua kiểm tra.

Công thức toàn cục seed0: `B+0.1*(clip(PCA-1,0,3)+clip((HM-q95)/width,0,10))`. Dùng cùng private component caches đã xác nhận bằng combined A10 base, original A100 PCA và H100 mining. Tám public fixtures nativeF16 khớp bit giữa Windows/Modal. Mask mạnh gốc giữ nguyên; bản sum10 hard-gate cũ vẫn được bảo toàn.

Public reused-development nativeF16 macro **0.701666108681**, so hard-gate0.688688427137. Paired seeds1/2 đạt0.700741740188/0.700743328620, qua primary/bốn historical contrasts trên8 nhóm và6 nhóm mở rộng. Chưa có private quality, web score hoặc F1 improvement mới được xác nhận.

Các family debias/rank/locality, linear/nonlinear direction và uniform/RGB refinement đã hoàn tất các nhánh được mở theo protocol. Không candidate nào vượt đủ safeguards; giữ ungated. Xem [quyết định](../docs/33-trial-decision.md), [matched family](56-matched-native-family.md), [nonlinear pilot](58-directed-public-pilot.md), [spatial refinement](60-spatial-refinement.md). Helper early exit riêng giữ feature chính xác và cải thiện warm feature runtime trong [profile](59-native-early-exit.md).

598 CPU tests pass; lint và publication audit được ghi riêng. Các app cloud của lượt này đã dừng; trần tích lũy30USD/account và overhead reserve2USD được giữ trong các budget receipts. Các lần xuất/lookup lỗi trước đó cùng reservation được giữ nguyên trong lịch sử, không dùng chất lượng private để quyết định recovery.

Meter tích lũy chụp lúc khoảng 05:35 ngày 08/12/2026 (Asia/Saigon):

| Modal account | Meter USD | Tác vụ đang chạy |
|---|---:|---:|
{budget_rows}

Meter có thể được nhà cung cấp cập nhật trễ hoặc điều chỉnh; không phải hóa đơn cuối. Các reservation cho lần lỗi, egress và overhead vẫn theo ledger từng round, không suy ra quyền chi thêm từ bảng này. Không còn thí nghiệm trả phí đang mở trong vòng bàn giao.

[R72 closeout](studies/modal/round72-ungated-finish/closeout.json), [qualification](studies/modal/ungated-public-qualification.json), [seed confirmation](53-ungated-seed-confirmation.md), [bản cũ](50-full-native-submission.md).
"""
    if retention:
        report += "\nCache tải tạm được giữ nguyên: bộ duyệt tự động từ chối thao tác xóa với lý do `blocked by policy`. Archive đã kiểm tra không bị ảnh hưởng.\n"
    (ROOT / "reports/55-ungated-trial-submission.md").write_bytes(report.encode())
    print(json.dumps({"ready": True, "archive": str(archive), "sha256": local["archive_sha256"], "bytes": local["archive_bytes"]}))


if __name__ == "__main__":
    main()
