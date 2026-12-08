# Bản nộp thử ungated sẵn sàng để nộp web

Cập nhật sau khi người dùng nộp, 08/12/2026: server đã trả AU-PRO **71,47 / 70,32**, SegF1 **53,79 / 51,69**, ClassF1 **79,10 / 79,46**. Xem [báo cáo trực quan](61-ungated-server-results.md). Nội dung dưới đây giữ vai trò biên bản kiểm tra trước lượt nộp; các receipt đã khóa không bị sửa theo điểm server.

08/12/2026, Asia/Saigon. **READY** sau checker chính thức, kiểm từng member trên cloud/local, whole-archive SHA và render/input lineage. Người dùng nộp thủ công.

[Archive](../artifacts/submissions/mvi-ad2-global-sum10-ungated-seed0-20261208/mvi-ad2-global-sum10-ungated-seed0-20261208.tar.gz) — **17,121,118,621 bytes**,17,12GB, được loại khỏi Git.

```text
b313e1369fdb19df4e6af1487d5347a3be6c9edc79b0bb315a17510f4449f468
```

[Hướng dẫn nộp](../artifacts/submissions/mvi-ad2-global-sum10-ungated-seed0-20261208/HUONG-DAN-NOP.txt), [checksums](../artifacts/submissions/mvi-ad2-global-sum10-ungated-seed0-20261208/SHA256SUMS.txt), [local readback](../artifacts/submissions/mvi-ad2-global-sum10-ungated-seed0-20261208/local-readback.json), [proof tổng hợp](studies/modal/ungated-native-submission-summary.json).

Đủ4090 originals ở8 nhóm, hai private splits,8180 native float16 TIFF/binary uint8 PNG. Không có RGB, GT, weights hoặc provenance sidecars bên trong archive. Mọi geometry, input SHA, map/mask SHA và tên file qua kiểm tra.

Công thức toàn cục seed0: `B+0.1*(clip(PCA-1,0,3)+clip((HM-q95)/width,0,10))`. Dùng cùng private component caches đã xác nhận bằng combined A10 base, original A100 PCA và H100 mining. Tám public fixtures nativeF16 khớp bit giữa Windows/Modal. Mask mạnh gốc giữ nguyên; bản sum10 hard-gate cũ vẫn được bảo toàn.

Public reused-development nativeF16 macro **0.701666108681**, so hard-gate0.688688427137. Paired seeds1/2 đạt0.700741740188/0.700743328620, qua primary/bốn historical contrasts trên8 nhóm và6 nhóm mở rộng. Chưa có private quality, web score hoặc F1 improvement mới được xác nhận.

Các family debias/rank/locality, linear/nonlinear direction và uniform/RGB refinement đã hoàn tất các nhánh được mở theo protocol. Không candidate nào vượt đủ safeguards; giữ ungated. Xem [quyết định](../docs/33-trial-decision.md), [matched family](56-matched-native-family.md), [nonlinear pilot](58-directed-public-pilot.md), [spatial refinement](60-spatial-refinement.md). Helper early exit riêng giữ feature chính xác và cải thiện warm feature runtime trong [profile](59-native-early-exit.md).

598 CPU tests pass; lint và publication audit được ghi riêng. Các app cloud của lượt này đã dừng; trần tích lũy30USD/account và overhead reserve2USD được giữ trong các budget receipts. Các lần xuất/lookup lỗi trước đó cùng reservation được giữ nguyên trong lịch sử, không dùng chất lượng private để quyết định recovery.

Meter tích lũy chụp lúc khoảng 05:35 ngày 08/12/2026 (Asia/Saigon):

| Modal account | Meter USD | Tác vụ đang chạy |
|---|---:|---:|
| 1 | 25.99395 | 0 |
| 2 | 21.96960 | 0 |
| 3 | 25.67180 | 0 |
| 4 | 23.99341 | 0 |
| 5 | 18.51840 | 0 |

Meter có thể được nhà cung cấp cập nhật trễ hoặc điều chỉnh; không phải hóa đơn cuối. Các reservation cho lần lỗi, egress và overhead vẫn theo ledger từng round, không suy ra quyền chi thêm từ bảng này. Không còn thí nghiệm trả phí đang mở trong vòng bàn giao.

[R72 closeout](studies/modal/round72-ungated-finish/closeout.json), [qualification](studies/modal/ungated-public-qualification.json), [seed confirmation](53-ungated-seed-confirmation.md), [bản cũ](50-full-native-submission.md).

Cache tải tạm được giữ nguyên: bộ duyệt tự động từ chối thao tác xóa với lý do `blocked by policy`. Archive đã kiểm tra không bị ảnh hưởng.
