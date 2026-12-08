# Kết quả server MVTec AD 2

LTD-GlobalSum10-Ungated-s0, ngày 08/12/2026

Bản ungated đạt AU-PRO@0,05 là 71,47 ở private và 70,32 ở private_mixed. So với v6, mức tăng là 8,50 và 9,59 điểm. AU-PRO đánh giá độ phủ vùng lỗi khi quét ngưỡng với false-positive rate tới 5%; SegF1 đánh giá mask nhị phân đã chọn. Map tốt hơn không tự động tạo mask tốt hơn.

- [Nguồn số liệu: ảnh người dùng, CSV lịch sử và receipt đối chiếu API](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/blob/research/modal-improvements-20261202/reports/studies/ad2-server/ungated-20261208/analysis.json)

| Chỉ số | Private | Mixed | Δ v6 P | Δ v6 M |
|---|---|---|---|---|
| AU-PRO@0,05 | 71,47 | 70,32 | +8,50 | +9,59 |
| ClassF1 | 79,10 | 79,46 | -0,18 | +0,01 |
| SegF1 | 53,79 | 51,69 | +0,03 | +0,02 |

![Kết quả server MVTec AD 2](figures/server-20261208-delta-v6.png)

Mọi số trong bảng và biểu đồ dùng thang 0-100. Delta là chênh lệch điểm tuyệt đối, không phải phần trăm tăng tương đối.

Sáu chỉ số trong ảnh người dùng đã được đối chiếu với API công khai: đúng tên phương pháp, URL dự án và sáu điểm trung bình. Runtime và bộ nhớ hiển thị n/a; giá trị 0 của API được hiểu là thiếu số đo, không phải 0 ms hoặc 0 MB.

## Từ v1 và v6 đến ungated

So sánh các bản nộp đã được server chấm

![Từ v1 và v6 đến ungated](figures/server-20261208-evolution.png)

AU-PRO private tăng từ 37,64 ở v1 lên 62,97 ở v6 và 71,47 ở ungated; split mixed tương ứng 35,11 → 60,73 → 70,32. So với v1, bản mới tăng 33,83 / 35,21 điểm AU-PRO.

| Khoảng cách private - mixed | v6 | Ungated |
|---|---|---|
| AU-PRO (điểm) | 2,24 | 1,15 |
| SegF1 (điểm) | 2,09 | 2,10 |

Khoảng cách AU-PRO giữa hai split thu hẹp 1,09 điểm. Đây là mô tả hai trung bình trên hai split khác nhau; không phải thử nghiệm ghép cặp chứng minh riêng tác động của ánh sáng. Khoảng cách SegF1 hầu như không đổi.

SegF1 chỉ tăng 0,03 / 0,02 điểm so với v6. ClassF1 đổi -0,18 / +0,01 điểm. Chưa có điểm từng nhóm hoặc dữ liệu sai số để đánh giá độ bất định; không tuyên bố các thay đổi nhỏ này có ý nghĩa thống kê.

## Giải thích mức tăng AU-PRO

Công thức đã khóa trước lượt nộp, áp dụng cùng cách cho 8 nhóm

![Giải thích mức tăng AU-PRO](figures/server-20261208-architecture.png)

Công thức chính xác: B + 0,1 × [clip(PCA - 1; 0; 3) + clip((HM - q95)/width; 0; 10)]. B là max của hai map DINO và native CNN đã chuẩn hóa. PCA, mining và thống kê tail được fit trên dữ liệu normal theo các vai trò đã khóa.

Bỏ support gate cho phép hai nguồn PCA/mining đóng góp cả khi B yếu. Nhánh mask nhị phân độc lập được giữ nguyên giữa đối chứng hard-gate và ungated hiện tại; vì thế ungating trực tiếp nhắm vào map liên tục, không tạo quy tắc mask mới.

Đối chứng nhân quả hiện có là public hard-gate so với ungated trên cùng cache: 68,868843 → 70,166611, tăng 1,297768 điểm. Gain server so với v6 bao gồm cả chuỗi thay đổi về supplier, backbone, tail và composition; không thể quy toàn bộ +8,50 / +9,59 cho việc bỏ gate.

- [Nguồn ablation cùng cache: R61 support gates](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/blob/research/modal-improvements-20261202/reports/51-support-gate-comparison.md)

Public development đã được dùng lại nhiều vòng. Public 70,166611, private 71,47 và mixed 70,32 là ba tập khác nhau; không gộp chúng để tạo một điểm kiểm định mới.

## Bằng chứng và giới hạn kỹ thuật

Ghi nhận cả kết quả âm và những việc chưa được đo

| Đối chứng / hướng | Kết quả đã có | Kết luận hiện tại |
|---|---|---|
| Ungated, seed1 / seed2 | Public 70,074174 / 70,074333; đủ gate | Giữ deployment seed0 |
| Debias / rank / locality | Không ứng viên qua đủ component + utility | Đóng family đã đăng ký |
| Directed ridge | Utility +0,501630 điểm; wall -1,299876 | Fail safeguard worst-group |
| Nonlinear direction | Add tốt nhất +0,179423 điểm; chưa đủ gate | Không mở full-eight |
| Uniform / RGB refinement | Public 69,623448 / 70,131487 < 70,166611 | Giữ map gốc |
| EVA early exit | Feature chính xác; warm speedup 1,15× / 1,98× | Chưa có end-to-end benchmark |

- [Nguồn các family đã khóa: quyết định trước lượt nộp](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/blob/research/modal-improvements-20261202/docs/33-trial-decision.md)

Archive gồm 4.090 ảnh với 8.180 TIFF/PNG native. Checker chính thức, kiểm từng member trên cloud/local, SHA toàn archive và render/input lineage đã đạt. Bộ kiểm thử tại thời điểm chốt có 598 CPU tests đạt; production chưa được thay bằng recipe nghiên cứu này.

Kết quả web hiện có chỉ là trung bình trên 8 nhóm. Chưa xác định được nhóm nào tạo gain private, mức sai lệch theo kích thước lỗi, CI hoặc nguyên nhân ClassF1 private giảm. Cần chẩn đoán trên public và normal; không suy đoán từ tổng điểm.

Không có số runtime/memory end-to-end đáng tin cậy để đưa vào bảng server. Profile 1,15× / 1,98× chỉ đo phần lấy feature đã warm trên 8 normal, không bao gồm toàn bộ pipeline.

## Khoảng cách đến top 100

Snapshot công khai ngày 08/12/2026, 1.117 result entries

![Khoảng cách đến top 100](figures/server-20261208-leaderboard.png)

| Chỉ số | Điểm | Hạng* | Mốc 100 | Còn thiếu |
|---|---|---|---|---|
| AU-PRO@0,05 private | 71,47 | 196 | 77,35 | 5,88 |
| AU-PRO@0,05 mixed | 70,32 | 105 | 70,82 | 0,50 |
| SegF1 private | 53,79 | 117 | 55,04 | 1,25 |
| SegF1 mixed | 51,69 | 91 | 50,99 | 0,00 |
| ClassF1 private | 79,10 | 149 | 79,52 | 0,42 |
| ClassF1 mixed | 79,46 | 94 | 79,44 | 0,00 |

Theo AU-PRO private, điểm 71,47 có hạng so sánh 196 và còn thiếu 5,88 điểm so với mốc 77,35. Mixed AU-PRO còn 0,50 điểm; private SegF1 còn 1,25 điểm. SegF1 mixed và ClassF1 mixed đã nằm trong top 100 theo từng chỉ số của snapshot này.

* Hạng = 1 + số điểm trung bình lớn hơn; điểm bằng nhau cùng hạng. Bảng gồm mọi result entry API trả về, không loại bản nộp trùng đội, không áp bộ lọc challenge. Snapshot không bảo đảm thứ hạng tương lai.

## Việc tiếp theo và nguồn kiểm chứng

Đề xuất sau khi đọc kết quả, chưa thực hiện thí nghiệm mới

| Ưu tiên | Việc cần làm | Điều kiện trước khi nộp tiếp |
|---|---|---|
| 1. Nhánh mask | Chẩn đoán FP/FN, lỗi nhỏ và normal FPR trên public; tách map mạnh khỏi quyết định mask | Khóa một family hữu hạn, đối chứng mask hiện tại; kiểm đủ 8 nhóm và ClassF1 |
| 2. Hiệu năng | Đo end-to-end trên cùng máy; batch1, cold/warm, VRAM/RAM; đối chứng early exit | Feature/map/mask qua parity; công bố rõ phần việc nằm trong timing |
| 3. Map liên tục | Giữ ungated làm đối chứng; chỉ mở cơ chế có normal/proxy và lý do độc lập | Qua full-eight, worst-group, regular/shift, seed và F16 gates đã khóa |

Không dùng điểm private để quét ngưỡng, chọn category hoặc thay family sau kết quả. Các private splits đã có feedback qua nhiều bản nộp; một lượt nộp tiếp theo không còn là xác nhận hoàn toàn độc lập. Vòng tài liệu này không chạy thêm Modal hoặc tạo archive mới.

Bản được chấm theo quy trình người dùng là ungated seed0, archive 17.121.118.621 byte. SHA-256 local: b313e1369fdb19df4e6af1487d5347a3be6c9edc79b0bb315a17510f4449f468. Ảnh/API không trả SHA của file upload; liên kết archive với lượt nộp dựa trên workflow, tên và ngày người dùng cung cấp.

- [Nguồn server và các phân phối điểm đã lưu](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/tree/research/modal-improvements-20261202/reports/studies/ad2-server/ungated-20261208)
- [Báo cáo bàn giao archive và bằng chứng kiểm tra](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/blob/research/modal-improvements-20261202/reports/55-ungated-trial-submission.md)
- [R61 / R63: ablation support gate và xác nhận seed](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/blob/research/modal-improvements-20261202/reports/53-ungated-seed-confirmation.md)
- [Kế hoạch sau server: chẩn đoán mask và đo runtime](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/blob/research/modal-improvements-20261202/docs/34-post-server-results-and-next-work.md)
- [API leaderboard công khai, nguồn snapshot](https://www.benchmark.mvtec.com/v1/leaderboard)
- [MVTec AD 2: benchmark và công cụ đo runtime/memory](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)

Ngày báo cáo theo Asia/Saigon. Các con số server là số đã hiển thị, không bổ sung chữ số không có trong nguồn. JSON/CSV và source tạo hình đi kèm trong repository để kiểm lại phép tính.
