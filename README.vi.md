# MVTec Visual Inspector

[![CI](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/workflows/ci.yml/badge.svg)](https://github.com/ThanhDatVN/MVTec-Visual-Inspector/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**Phát hiện lỗi công nghiệp và xác định vùng bất thường từ ảnh huấn luyện chỉ chứa sản phẩm bình thường.**
Dự án của [ThanhDatVN](https://github.com/ThanhDatVN), nghiên cứu PatchCore, ảnh hưởng của thay đổi
chiếu sáng và hệ thống kết hợp DINOv3 + PatchCore.

[English](README.md) · **Tiếng Việt**

## Bài toán và phương pháp

Trong kiểm tra chất lượng công nghiệp, ảnh bình thường thường dễ thu thập hơn ảnh lỗi.
Dự án khảo sát khả năng học từ ảnh bình thường, sau đó chấm điểm bất thường cho từng ảnh
và xác định vùng lỗi ở mức pixel, với giới hạn tài nguyên và điều kiện chiếu sáng thay đổi.

- **Dữ liệu:** VisA, MPDD và MVTec AD 2.
- **Phương pháp:** baseline đơn giản, PatchCore, kiểm tra độ bền vững và kết hợp đặc trưng DINOv3.
- **Đánh giá:** ghi quy tắc quyết định trước các thí nghiệm tương ứng; phân biệt tập phát triển,
  tập xác nhận và kết quả từ máy chủ đánh giá riêng của MVTec.
- **Sản phẩm:** package Python, bộ chạy thí nghiệm, bốn notebook, báo cáo, API FastAPI và demo Gradio.
- **Phần cứng:** pipeline AD 2 cuối cùng chạy trên RTX 3050 4 GB; các đợt quét VisA dùng Tesla T4 từ xa.

## Kết quả

Điểm đã ghi nhận từ máy chủ MVTec AD 2, **thang 0–100**, càng cao càng tốt.
Mỗi ô có dạng `test_private / test_private_mixed`.

| Hệ thống | AU-PRO@0.05 | SegF1 | ClassF1 |
|---|---:|---:|---:|
| v1: PatchCore, WRN50, 640 px | 37.64 / 35.11 | 26.42 / 23.01 | 73.91 / 76.21 |
| **v6: DINOv3 ViT-H+ theo ô ảnh + WRN50, học kết hợp bản đồ** | **62.97 / 60.73** | **53.76 / 51.67** | **79.28 / 79.45** |

Nguồn: [bảng điểm đã lưu](reports/studies/ad2-server/server_means.csv),
[hồ sơ nộp kết quả](reports/studies/s1-submission/) và
[phân tích](reports/00-final-report.md#55-the-servers-verdict-s2).
Máy chủ không cung cấp thời gian chạy và bộ nhớ cho v6.

![Kết quả máy chủ MVTec AD 2 và các hệ thống tham chiếu](reports/figures/fig1_server_comparison.png)

Quá trình nghiên cứu gồm ba bước:

1. **Xây dựng baseline:** công thức PatchCore 640 px đã cố định đạt image AUROC **0.981**
   trên chín nhóm VisA giữ riêng và **0.943** trên MPDD
   ([VisA](reports/09-visa-confirmation.md), [MPDD](reports/10-mpdd-transfer.md)).
2. **Phân tích thất bại:** cùng công thức chỉ đạt AUROC **0.685** trên MVTec AD 2.
   Thay đổi chiếu sáng gây nhiều báo động giả; các giải pháp hiệu chỉnh đã thử chưa khắc phục được
   ([báo cáo](reports/12-ad2-lighting-and-resolution.md)).
3. **Cải thiện định vị lỗi:** kết hợp bản đồ DINOv3 và WRN50, quy tắc tạo mask cố định và
   bộ hồi quy logistic nhỏ để tạo hệ thống v6
   ([E21–E23](reports/13-ad2-localization-and-server.md)).

**Cách đọc số liệu:** `test_public` của AD 2 trở thành tập phát triển sau E13. Kết quả đã tinh chỉnh
trên tập này không phải ước lượng trên dữ liệu giữ riêng. Điểm từ máy chủ riêng được trình bày
tách biệt. Xem [giới hạn khi chuyển ngưỡng](reports/00-final-report.md#62-thresholds-where-development-optimism-lives)
và [41 kết quả âm](reports/14-negative-results.md).

## Chạy thử

Dùng **Python 3.10–3.12**; Python 3.11 là môi trường tham chiếu. Mở terminal tại thư mục gốc dự án.

<details open>
<summary>Windows PowerShell</summary>

```powershell
git clone https://github.com/ThanhDatVN/MVTec-Visual-Inspector.git
cd MVTec-Visual-Inspector
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

Nếu máy chặn kích hoạt script, thay `python` bằng `.\.venv\Scripts\python.exe`
và `inspector` bằng `.\.venv\Scripts\inspector.exe`.

</details>

<details>
<summary>Linux / macOS</summary>

```bash
git clone https://github.com/ThanhDatVN/MVTec-Visual-Inspector.git
cd MVTec-Visual-Inspector
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

</details>

Các lệnh sau **không cần GPU hoặc tải bộ dữ liệu**:

```bash
python -m inspector --version
python -m pytest -q
inspector fixtures --out data/synthetic
inspector audit -c configs/data/synth_strip.yaml --data-root data/synthetic
inspector run -c configs/data/synth_strip.yaml --data-root data/synthetic --methods mean_intensity --seeds 0 --registry artifacts/smoke/runs
inspector results --registry artifacts/smoke/runs --out artifacts/smoke/results.csv
```

Dữ liệu tổng hợp giúp kiểm tra toàn bộ luồng tạo dữ liệu → kiểm tra split → huấn luyện → đánh giá
→ xuất bảng kết quả. Đây là bước kiểm tra cài đặt, không phải thí nghiệm benchmark.

## Tái lập thí nghiệm

Cài [PyTorch và torchvision](https://pytorch.org/get-started/locally/) phù hợp CPU/CUDA, sau đó:

```bash
python -m pip install -e ".[torch,notebook,benchmark]"
inspector fetch visa --out data/raw
inspector audit -c configs/data/visa_pcb1.yaml --data-root data/raw/VisA_20220922
inspector run -c configs/data/visa_pcb1.yaml -c configs/recipes/confirmation-v1-patchcore-640.yaml --data-root data/raw/VisA_20220922 --categories pcb1 --seeds 0 1 2 --registry artifacts/reproduction/runs
```

Lần chạy mô hình đầu tiên tải trọng số pretrained. Xem [hướng dẫn cấu hình](configs/README.md)
và [báo cáo §9](reports/00-final-report.md#9-reproducing-the-results) để tái lập pipeline AD 2.
Ghi kết quả chạy mới vào `artifacts/` để giữ nguyên bằng chứng thí nghiệm đã công bố.

| Notebook | Nội dung | Điều kiện |
|---|---|---|
| [01 · Dữ liệu và EDA](notebooks/01_laptop_data_and_eda.ipynb) | Tải, kiểm tra, khảo sát dữ liệu và baseline | VisA; GPU cho các cell PatchCore |
| [02 · Thí nghiệm VisA](notebooks/02_visa_gpu_experiments.ipynb) | Quét cấu hình, robustness, đối chiếu thư viện, MPDD | VisA / MPDD, CUDA; mặc định chỉ in lệnh |
| [03 · Pipeline AD 2](notebooks/03_mvtec_ad2_pipeline.ipynb) | Xác nhận, kết hợp bản đồ, quy tắc mask, xuất v6 | AD 2, CUDA, thời gian tính toán lớn; bước nặng mặc định tắt |
| [04 · Kết quả và biểu đồ](notebooks/04_results_and_figures.ipynb) | Đọc bảng đã lưu và tạo lại biểu đồ | CPU; không cần dữ liệu hoặc trọng số |

## Cấu trúc dự án

| Thư mục / tệp | Vai trò |
|---|---|
| [`src/inspector/`](docs/architecture.md) | Mã tái sử dụng: dữ liệu, mô hình, metric, đánh giá, API |
| [`configs/`](configs/README.md) | Cấu hình dữ liệu, mô hình và công thức thí nghiệm |
| [`scripts/`](scripts/README.md) | Điều phối thí nghiệm, phân tích và xuất kết quả |
| [`notebooks/`](notebooks/README.md) | Bốn notebook gọi package và script theo thứ tự nghiên cứu |
| [`docs/`](docs/README.md) | Giao thức, định nghĩa metric, kế hoạch và nhật ký quyết định |
| [`reports/`](reports/README.md) | Báo cáo tổng hợp, báo cáo từng thí nghiệm và số liệu |
| [`tests/`](CONTRIBUTING.md) | Kiểm thử chức năng, metric, rò rỉ split và loại trừ ảnh dữ liệu |
| `data/`, `artifacts/` | Dữ liệu và đầu ra cục bộ; chỉ manifest dữ liệu được theo dõi bằng Git |

**Thứ tự đọc:** README → [báo cáo tổng hợp](reports/00-final-report.md) →
[danh mục thí nghiệm](reports/README.md) → [giao thức và quyết định](docs/README.md).
Để sửa mã, đọc [hướng dẫn phát triển](CONTRIBUTING.md).

## API và demo

Cài thêm `python -m pip install -e ".[torch,serve]"`, xuất một detector bằng `inspector export`,
rồi chạy `inspector serve --artifact artifacts/pcb1` hoặc
`inspector demo --artifact artifacts/pcb1`.
[Ví dụ đầy đủ](README.md#serve-an-exported-detector) dùng công thức PatchCore v1;
pipeline nghiên cứu v6 chạy qua các script AD 2.

API có `GET /health` và `POST /predict`; bộ kiểm tra đầu vào có thể trả về `refused` khi ảnh quá mờ
hoặc độ phơi sáng nằm ngoài vùng hiệu chuẩn. Xem [MODEL_CARD.md](MODEL_CARD.md) về mục đích sử dụng
và các giới hạn.

## Giấy phép và trích dẫn

Mã của dự án dùng **MIT** ([LICENSE](LICENSE)); mã tham chiếu anomalib dùng **Apache-2.0**.
VisA dùng **CC BY 4.0**; MPDD và MVTec AD 2 dùng **CC BY-NC-SA 4.0**.
Trọng số DINOv3 có giấy phép riêng của Meta. Repository không phân phối ảnh bộ dữ liệu,
trọng số hoặc memory bank đã huấn luyện; biểu đồ báo cáo chỉ thể hiện số liệu.

Ghi công dữ liệu và thư viện: [ATTRIBUTION.md](ATTRIBUTION.md), [NOTICE](NOTICE).
Trích dẫn dự án: [CITATION.cff](CITATION.cff) hoặc nút **Cite this repository** trên GitHub.
