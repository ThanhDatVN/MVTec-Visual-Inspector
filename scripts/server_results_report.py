# ruff: noqa: E402, RUF001
"""Build metric-only figures, an editable report and a standalone results dashboard.

Inputs are the owner's screenshot transcription, historical server CSV and a public
leaderboard aggregate snapshot. No private category scores, images or GT are read.
Optional document dependencies live in artifacts/runtime/report-deps on Windows.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import sys
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ROOT / "artifacts/runtime/report-deps"
if EXTRA.is_dir():
    sys.path.insert(0, str(EXTRA))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STUDY = ROOT / "reports/studies/ad2-server/ungated-20261208"
SCRATCH = ROOT / "artifacts/reports/server-20261208"
FIGURES = ROOT / "reports/figures"
METHOD = "LTD-GlobalSum10-Ungated-s0"
RECIPE = "ungated-sum10-seed0"
BRANCH_URL = "https://github.com/ThanhDatVN/MVTec-Visual-Inspector/tree/research/modal-improvements-20261202"
BLUE, TEAL, GRAY, INK, RED = "#185eb4", "#008276", "#788496", "#14283f", "#ba3340"
FIELDS = ("aupro_005", "classf1", "segf1")
TITLES = {"aupro_005": "AU-PRO@0,05", "classf1": "ClassF1", "segf1": "SegF1"}
SPLITS = ("test_private", "test_private_mixed")
API_METRICS = {"AucPro": ("test_private", "aupro_005"), "AucProMixed": ("test_private_mixed", "aupro_005"),
               "ClassF1": ("test_private", "classf1"), "ClassF1Mixed": ("test_private_mixed", "classf1"),
               "SegF1": ("test_private", "segf1"), "SegF1Mixed": ("test_private_mixed", "segf1")}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2)+"\n").encode())


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def decimal_difference(a, b):
    return float(Decimal(str(a))-Decimal(str(b)))


def fmt(value, signed=False):
    return (f"{value:+.2f}" if signed else f"{value:.2f}").replace(".", ",")


def data():
    current = read(STUDY / "screenshot-transcription.json")
    assert current["method_name"] == METHOD
    with (ROOT / "reports/studies/ad2-server/server_means.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    history = {recipe: {split: {key: float(next(row for row in rows if row["recipe"] == recipe and row["split"] == split)[key])
                               for key in FIELDS} for split in SPLITS} for recipe in ("v1", "v6")}
    history[RECIPE] = current["metrics_points"]
    delta = {split: {key: decimal_difference(current["metrics_points"][split][key], history["v6"][split][key])
                     for key in FIELDS} for split in SPLITS}
    if (SCRATCH / "leaderboard-raw.json").exists():
        fetch = read(SCRATCH / "leaderboard-fetch.json")
        leaderboard = read(SCRATCH / "leaderboard-raw.json")
        assert hashlib.sha256((SCRATCH / "leaderboard-raw.json").read_bytes()).hexdigest() == fetch["sha256"]
        own = [row for row in leaderboard if row["methodName"] == METHOD]
        score_lists = {metric: sorted((float(row[metric]["avgScore"]) for row in leaderboard), reverse=True) for metric in API_METRICS}
    else:
        snapshot = read(STUDY / "public-api-crosscheck.json")
        fetch = snapshot["fetch"]
        own = [snapshot["matched_entry"]]
        score_path = STUDY / "leaderboard-score-distributions.json"
        assert hashlib.sha256(score_path.read_bytes()).hexdigest() == snapshot["score_distributions_sha256"]
        score_lists = read(score_path)
    assert fetch["sha256"] == "47dc1da98ef384ce1ce071466b33cecad7fe2e5d441536ed92864a14f851271c"
    assert fetch["entries"] == 1117
    assert len(own) == 1 and own[0]["projectUrl"].strip() == BRANCH_URL
    assert all(own[0][metric]["avgScore"] == current["metrics_points"][split][field]
               for metric, (split, field) in API_METRICS.items())
    targets, distributions = {}, {}
    for metric, (split, field) in API_METRICS.items():
        # Deliberately do not access objScores / category-level private feedback.
        scores = score_lists[metric]
        assert len(scores) == 1117 and all(0 <= score <= 100 for score in scores)
        value = current["metrics_points"][split][field]
        rank = 1+sum(score > value for score in scores)
        targets[metric] = {"split": split, "field": field, "score": value, "score_competition_rank": rank,
                           "position_100_score": scores[99], "gap_to_100_points": max(0, decimal_difference(scores[99], value))}
        distributions[metric] = scores
    result = {"method_name": METHOD, "submission_date": "2026-12-08", "scale": "points out of 100",
              "history": history, "delta_vs_v6_points": delta,
              "private_minus_mixed_aupro_points": {recipe: decimal_difference(values[SPLITS[0]]["aupro_005"], values[SPLITS[1]]["aupro_005"])
                                                   for recipe, values in history.items()},
              "source_kind": "user-provided screenshot, independently cross-checked against public API aggregates",
              "source_files": {"historical_server_csv": "reports/studies/ad2-server/server_means.csv",
                               "screenshot_transcription": "reports/studies/ad2-server/ungated-20261208/screenshot-transcription.json",
                               "support_gate_ablation": "reports/51-support-gate-comparison.md",
                               "archive_readiness": "reports/55-ungated-trial-submission.md"},
              "public_crosscheck": {"passed": True, "exact_method_name_and_project_url_match": True,
                                    "all_six_displayed_scores_match": True,
                                    "raw_api_runtime_memory_zero_are_missing": True,
                                    "api_leaderboard_date_unix": own[0]["leaderboardDate"]},
              "runtime_ms": None, "memory_mb": None, "private_category_breakdown_used": False,
              "leaderboard": {"source": fetch["source"], "observed_at_asia_saigon": fetch["retrieved_at_asia_saigon"],
                              "sha256": fetch["sha256"], "entries": fetch["entries"], "targets": targets,
                              "rank_rule": "1 + count of strictly greater aggregate scores; ties share rank",
                              "scope": "all public general entries, not unique teams or challenge eligibility"},
              "causal_attribution_of_server_gain_to_support_gate": False,
              "statistical_significance_established": False}
    STUDY.mkdir(parents=True, exist_ok=True)
    write_json(STUDY / "analysis.json", result)
    write_json(STUDY / "leaderboard-score-distributions.json", distributions)
    entry = {key: own[0][key] for key in ("methodName", "projectUrl", "leaderboardDate", "projectRuntime", "projectMemory")}
    entry.update({metric: {"avgScore": own[0][metric]["avgScore"]} for metric in API_METRICS})
    write_json(STUDY / "public-api-crosscheck.json", {
        "fetch": {key: fetch[key] for key in ("source", "retrieved_at_asia_saigon", "bytes", "sha256", "entries")},
        "matched_entry": entry,
        "score_distributions_sha256": hashlib.sha256((STUDY / "leaderboard-score-distributions.json").read_bytes()).hexdigest(),
        "category_level_scores_included": False,
        "rebuild": "Stored aggregate distributions and exact matched public entry suffice; raw API snapshot remains local only"})
    columns = ["recipe", "submission", "date", "split", *FIELDS, "runtime_ms", "memory_mb", "source"]
    for split in SPLITS:
        matching = [row for row in rows if row["recipe"] == RECIPE and row["split"] == split]
        expected = {key: f"{current['metrics_points'][split][key]:.2f}" for key in FIELDS}
        if matching:
            assert len(matching) == 1 and all(float(matching[0][key]) == float(expected[key]) for key in FIELDS)
        else:
            rows.append({"recipe": RECIPE, "submission": METHOD+" (archive sha256 "+current["local_archive_sha256"]+")",
                         "date": "2026-12-08", "split": split, **expected, "runtime_ms": "", "memory_mb": "",
                         "source": "owner screenshot; exact method/project and all six aggregate metrics cross-checked with public API on 2026-12-08; runtime/memory n/a"})
    with (ROOT / "reports/studies/ad2-server/server_means.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return result


def figure_style():
    plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.titlelocation": "left",
                         "axes.titlesize": 12, "axes.titleweight": "bold", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                         "axes.edgecolor": "#cdd6df", "figure.facecolor": "white", "axes.facecolor": "white",
                         "grid.color": "#e5eaf0", "grid.linewidth": .7})


def save_figure(fig, stem):
    name = "server-20261208-"+stem
    fig.savefig(FIGURES / (name+".png"), dpi=190, bbox_inches="tight", pad_inches=.16)
    fig.savefig(FIGURES / (name+".svg"), bbox_inches="tight", pad_inches=.16)
    svg_path = FIGURES / (name+".svg")
    svg_path.write_bytes(("\n".join(line.rstrip() for line in svg_path.read_text(encoding="utf-8").splitlines())+"\n").encode())
    plt.close(fig)
    return FIGURES / (name+".png")


def figures(result):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure_style()
    history = result["history"]
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.7))
    for ax, field in zip(axes, ("aupro_005", "segf1", "classf1")):
        for split, color, label, marker in ((SPLITS[0], BLUE, "private", "o"), (SPLITS[1], TEAL, "private_mixed", "s")):
            y = [history[recipe][split][field] for recipe in ("v1", "v6", RECIPE)]
            ax.plot(range(3), y, marker=marker, color=color, linewidth=2, label=label, markersize=5)
            ax.annotate(fmt(y[-1]), (2, y[-1]), xytext=(-3, 10 if split == SPLITS[0] else -17),
                        textcoords="offset points", color=color, fontsize=10, ha="right")
        ax.set(xticks=range(3), xticklabels=["v1", "v6", "Ungated"], ylim=(0, 100), title=TITLES[field])
        ax.grid(axis="y")
        ax.set_ylabel("Điểm / 100" if field == "aupro_005" else "")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout(w_pad=1.5)
    evolution = save_figure(fig, "evolution")
    fig, ax = plt.subplots(figsize=(9.8, 3.6))
    labels, values, colors = [], [], []
    for field in FIELDS:
        for split, suffix in ((SPLITS[0], "private"), (SPLITS[1], "mixed")):
            labels.append(TITLES[field]+"  -  "+suffix)
            value = result["delta_vs_v6_points"][split][field]
            values.append(value)
            colors.append(RED if value < 0 else BLUE if field == "aupro_005" else TEAL)
    ax.barh(range(6), values, color=colors, height=.53)
    for i, value in enumerate(values):
        ax.text(max(.12, value+.16), i, fmt(value, True), va="center", color=colors[i], fontweight="bold")
    ax.axvline(0, color=GRAY, linewidth=.8)
    ax.set(yticks=range(6), yticklabels=labels, xlim=(-.55, 11.1), xlabel="Chênh lệch tuyệt đối so với v6 (điểm / 100)")
    ax.invert_yaxis()
    ax.grid(axis="x")
    fig.tight_layout()
    delta = save_figure(fig, "delta-v6")
    fig, ax = plt.subplots(figsize=(9.8, 4))
    ordered = ("AucPro", "AucProMixed", "SegF1", "SegF1Mixed", "ClassF1", "ClassF1Mixed")
    names = []
    for i, metric in enumerate(ordered):
        row = result["leaderboard"]["targets"][metric]
        color = TEAL if row["score_competition_rank"] <= 100 else BLUE
        ax.plot([row["score"], row["position_100_score"]], [i, i], color="#c3ceda", linewidth=4)
        ax.scatter(row["score"], i, color=color, s=45, zorder=3)
        ax.scatter(row["position_100_score"], i, color=GRAY, marker="|", s=160, linewidth=2, zorder=3)
        ax.text(85.8, i, f"#{row['score_competition_rank']}   thiếu {fmt(row['gap_to_100_points'])}", va="center", fontsize=9)
        names.append(TITLES[row["field"]]+("  -  mixed" if row["split"] == SPLITS[1] else "  -  private"))
    ax.set(yticks=range(6), yticklabels=names, xlim=(47, 103), xticks=[50, 60, 70, 80], xlabel="Điểm / 100; chấm tròn: bản nộp, vạch đứng: vị trí 100")
    ax.invert_yaxis()
    ax.grid(axis="x")
    fig.tight_layout()
    ranking = save_figure(fig, "leaderboard")
    fig, ax = plt.subplots(figsize=(10.4, 4))
    ax.set(xlim=(0, 10.4), ylim=(0, 4))
    ax.axis("off")

    def box(x, y, w, h, text, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.06,rounding_size=.08", fc="white", ec=color, lw=1.4))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=10, color=color, linespacing=1.45)

    def arrow(a, b, color=GRAY):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3))

    box(.15, 2.65, 2.1, .85, "DINO / native CNN\nB = max hai map")
    box(.15, 1.55, 2.1, .75, "7B PCA residual\nnormal-tail PCA")
    box(.15, .45, 2.1, .75, "Normal hard-mining\nnormal-tail HM")
    box(3, 1.45, 2.4, 1.3, "Cộng toàn cục\nseed0, không gate\nB + 0,1 × (PCA + HM)")
    box(6.15, 1.7, 1.95, .8, "Map liên tục\nTIFF float16")
    box(8.7, 1.7, 1.45, .8, "AU-PRO\n71,47 / 70,32", TEAL)
    for y in (3.07, 1.93, .83):
        arrow((2.3, y), (2.95, 2.1))
    arrow((5.45, 2.1), (6.08, 2.1))
    arrow((8.16, 2.1), (8.63, 2.1))
    box(3.0, .13, 2.4, .72, "Nhánh mask đã khóa\nkhông đổi bởi ungating", GRAY)
    box(6.15, .13, 1.95, .72, "Mask nhị phân\nPNG 0 / 255", GRAY)
    box(8.7, .13, 1.45, .72, "SegF1 / ClassF1", GRAY)
    arrow((5.45, .49), (6.08, .49))
    arrow((8.16, .49), (8.63, .49))
    architecture = save_figure(fig, "architecture")
    return {"evolution": evolution, "delta": delta, "ranking": ranking, "architecture": architecture}


def content(result, images):
    private, mixed = (result["history"][RECIPE][split] for split in SPLITS)
    comparison = [[TITLES[key], fmt(private[key]), fmt(mixed[key]), fmt(result["delta_vs_v6_points"][SPLITS[0]][key], True),
                   fmt(result["delta_vs_v6_points"][SPLITS[1]][key], True)] for key in FIELDS]
    leaderboard_rows = []
    for metric in ("AucPro", "AucProMixed", "SegF1", "SegF1Mixed", "ClassF1", "ClassF1Mixed"):
        row = result["leaderboard"]["targets"][metric]
        label = TITLES[row["field"]]+(" mixed" if row["split"] == SPLITS[1] else " private")
        leaderboard_rows.append([label, fmt(row["score"]), str(row["score_competition_rank"]), fmt(row["position_100_score"]), fmt(row["gap_to_100_points"])])
    return [
        {"title": "Kết quả server MVTec AD 2", "subtitle": "LTD-GlobalSum10-Ungated-s0, ngày 08/12/2026",
         "blocks": [
             ("p", "Bản ungated đạt AU-PRO@0,05 là 71,47 ở private và 70,32 ở private_mixed. So với v6, mức tăng là 8,50 và 9,59 điểm. AU-PRO đánh giá độ phủ vùng lỗi khi quét ngưỡng với false-positive rate tới 5%; SegF1 đánh giá mask nhị phân đã chọn. Map tốt hơn không tự động tạo mask tốt hơn."),
             ("links", [("Nguồn số liệu: ảnh người dùng, CSV lịch sử và receipt đối chiếu API", BRANCH_URL.replace("/tree/", "/blob/")+"/reports/studies/ad2-server/ungated-20261208/analysis.json")]),
             ("table", (["Chỉ số", "Private", "Mixed", "Δ v6 P", "Δ v6 M"], comparison)),
             ("image", images["delta"]),
             ("note", "Mọi số trong bảng và biểu đồ dùng thang 0-100. Delta là chênh lệch điểm tuyệt đối, không phải phần trăm tăng tương đối."),
             ("p", "Sáu chỉ số trong ảnh người dùng đã được đối chiếu với API công khai: đúng tên phương pháp, URL dự án và sáu điểm trung bình. Runtime và bộ nhớ hiển thị n/a; giá trị 0 của API được hiểu là thiếu số đo, không phải 0 ms hoặc 0 MB."),
         ]},
        {"title": "Từ v1 và v6 đến ungated", "subtitle": "So sánh các bản nộp đã được server chấm",
         "blocks": [
             ("image", images["evolution"]),
             ("p", "AU-PRO private tăng từ 37,64 ở v1 lên 62,97 ở v6 và 71,47 ở ungated; split mixed tương ứng 35,11 → 60,73 → 70,32. So với v1, bản mới tăng 33,83 / 35,21 điểm AU-PRO."),
             ("table", (["Khoảng cách private - mixed", "v6", "Ungated"], [
                 ["AU-PRO (điểm)", "2,24", "1,15"], ["SegF1 (điểm)", "2,09", "2,10"]])),
             ("p", "Khoảng cách AU-PRO giữa hai split thu hẹp 1,09 điểm. Đây là mô tả hai trung bình trên hai split khác nhau; không phải thử nghiệm ghép cặp chứng minh riêng tác động của ánh sáng. Khoảng cách SegF1 hầu như không đổi."),
             ("p", "SegF1 chỉ tăng 0,03 / 0,02 điểm so với v6. ClassF1 đổi -0,18 / +0,01 điểm. Chưa có điểm từng nhóm hoặc dữ liệu sai số để đánh giá độ bất định; không tuyên bố các thay đổi nhỏ này có ý nghĩa thống kê."),
         ]},
        {"title": "Giải thích mức tăng AU-PRO", "subtitle": "Công thức đã khóa trước lượt nộp, áp dụng cùng cách cho 8 nhóm",
         "blocks": [
             ("image", images["architecture"]),
             ("p", "Công thức chính xác: B + 0,1 × [clip(PCA - 1; 0; 3) + clip((HM - q95)/width; 0; 10)]. B là max của hai map DINO và native CNN đã chuẩn hóa. PCA, mining và thống kê tail được fit trên dữ liệu normal theo các vai trò đã khóa."),
             ("p", "Bỏ support gate cho phép hai nguồn PCA/mining đóng góp cả khi B yếu. Nhánh mask nhị phân độc lập được giữ nguyên giữa đối chứng hard-gate và ungated hiện tại; vì thế ungating trực tiếp nhắm vào map liên tục, không tạo quy tắc mask mới."),
             ("p", "Đối chứng nhân quả hiện có là public hard-gate so với ungated trên cùng cache: 68,868843 → 70,166611, tăng 1,297768 điểm. Gain server so với v6 bao gồm cả chuỗi thay đổi về supplier, backbone, tail và composition; không thể quy toàn bộ +8,50 / +9,59 cho việc bỏ gate."),
             ("links", [("Nguồn ablation cùng cache: R61 support gates", BRANCH_URL.replace("/tree/", "/blob/")+"/reports/51-support-gate-comparison.md")]),
             ("note", "Public development đã được dùng lại nhiều vòng. Public 70,166611, private 71,47 và mixed 70,32 là ba tập khác nhau; không gộp chúng để tạo một điểm kiểm định mới."),
         ]},
        {"title": "Bằng chứng và giới hạn kỹ thuật", "subtitle": "Ghi nhận cả kết quả âm và những việc chưa được đo",
         "blocks": [
             ("table", (["Đối chứng / hướng", "Kết quả đã có", "Kết luận hiện tại"], [
                 ["Ungated, seed1 / seed2", "Public 70,074174 / 70,074333; đủ gate", "Giữ deployment seed0"],
                 ["Debias / rank / locality", "Không ứng viên qua đủ component + utility", "Đóng family đã đăng ký"],
                 ["Directed ridge", "Utility +0,501630 điểm; wall -1,299876", "Fail safeguard worst-group"],
                 ["Nonlinear direction", "Add tốt nhất +0,179423 điểm; chưa đủ gate", "Không mở full-eight"],
                 ["Uniform / RGB refinement", "Public 69,623448 / 70,131487 < 70,166611", "Giữ map gốc"],
                 ["EVA early exit", "Feature chính xác; warm speedup 1,15× / 1,98×", "Chưa có end-to-end benchmark"],
             ])),
             ("links", [("Nguồn các family đã khóa: quyết định trước lượt nộp", BRANCH_URL.replace("/tree/", "/blob/")+"/docs/33-trial-decision.md")]),
             ("p", "Archive gồm 4.090 ảnh với 8.180 TIFF/PNG native. Checker chính thức, kiểm từng member trên cloud/local, SHA toàn archive và render/input lineage đã đạt. Bộ kiểm thử tại thời điểm chốt có 598 CPU tests đạt; production chưa được thay bằng recipe nghiên cứu này."),
             ("p", "Kết quả web hiện có chỉ là trung bình trên 8 nhóm. Chưa xác định được nhóm nào tạo gain private, mức sai lệch theo kích thước lỗi, CI hoặc nguyên nhân ClassF1 private giảm. Cần chẩn đoán trên public và normal; không suy đoán từ tổng điểm."),
             ("note", "Không có số runtime/memory end-to-end đáng tin cậy để đưa vào bảng server. Profile 1,15× / 1,98× chỉ đo phần lấy feature đã warm trên 8 normal, không bao gồm toàn bộ pipeline."),
         ]},
        {"title": "Khoảng cách đến top 100", "subtitle": "Snapshot công khai ngày 08/12/2026, 1.117 result entries",
         "blocks": [
             ("image", images["ranking"]),
             ("table", (["Chỉ số", "Điểm", "Hạng*", "Mốc 100", "Còn thiếu"], leaderboard_rows)),
             ("p", "Theo AU-PRO private, điểm 71,47 có hạng so sánh 196 và còn thiếu 5,88 điểm so với mốc 77,35. Mixed AU-PRO còn 0,50 điểm; private SegF1 còn 1,25 điểm. SegF1 mixed và ClassF1 mixed đã nằm trong top 100 theo từng chỉ số của snapshot này."),
             ("note", "* Hạng = 1 + số điểm trung bình lớn hơn; điểm bằng nhau cùng hạng. Bảng gồm mọi result entry API trả về, không loại bản nộp trùng đội, không áp bộ lọc challenge. Snapshot không bảo đảm thứ hạng tương lai."),
         ]},
        {"title": "Việc tiếp theo và nguồn kiểm chứng", "subtitle": "Đề xuất sau khi đọc kết quả, chưa thực hiện thí nghiệm mới",
         "blocks": [
             ("table", (["Ưu tiên", "Việc cần làm", "Điều kiện trước khi nộp tiếp"], [
                 ["1. Nhánh mask", "Chẩn đoán FP/FN, lỗi nhỏ và normal FPR trên public; tách map mạnh khỏi quyết định mask", "Khóa một family hữu hạn, đối chứng mask hiện tại; kiểm đủ 8 nhóm và ClassF1"],
                 ["2. Hiệu năng", "Đo end-to-end trên cùng máy; batch1, cold/warm, VRAM/RAM; đối chứng early exit", "Feature/map/mask qua parity; công bố rõ phần việc nằm trong timing"],
                 ["3. Map liên tục", "Giữ ungated làm đối chứng; chỉ mở cơ chế có normal/proxy và lý do độc lập", "Qua full-eight, worst-group, regular/shift, seed và F16 gates đã khóa"],
             ])),
             ("p", "Không dùng điểm private để quét ngưỡng, chọn category hoặc thay family sau kết quả. Các private splits đã có feedback qua nhiều bản nộp; một lượt nộp tiếp theo không còn là xác nhận hoàn toàn độc lập. Vòng tài liệu này không chạy thêm Modal hoặc tạo archive mới."),
             ("p", "Bản được chấm theo quy trình người dùng là ungated seed0, archive 17.121.118.621 byte. SHA-256 local: b313e1369fdb19df4e6af1487d5347a3be6c9edc79b0bb315a17510f4449f468. Ảnh/API không trả SHA của file upload; liên kết archive với lượt nộp dựa trên workflow, tên và ngày người dùng cung cấp."),
             ("links", [
                 ("Nguồn server và các phân phối điểm đã lưu", BRANCH_URL+"/reports/studies/ad2-server/ungated-20261208"),
                 ("Báo cáo bàn giao archive và bằng chứng kiểm tra", BRANCH_URL.replace("/tree/", "/blob/")+"/reports/55-ungated-trial-submission.md"),
                 ("R61 / R63: ablation support gate và xác nhận seed", BRANCH_URL.replace("/tree/", "/blob/")+"/reports/53-ungated-seed-confirmation.md"),
                 ("Kế hoạch sau server: chẩn đoán mask và đo runtime", BRANCH_URL.replace("/tree/", "/blob/")+"/docs/34-post-server-results-and-next-work.md"),
                 ("API leaderboard công khai, nguồn snapshot", "https://www.benchmark.mvtec.com/v1/leaderboard"),
                 ("MVTec AD 2: benchmark và công cụ đo runtime/memory", "https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2"),
             ]),
             ("note", "Ngày báo cáo theo Asia/Saigon. Các con số server là số đã hiển thị, không bổ sung chữ số không có trong nguồn. JSON/CSV và source tạo hình đi kèm trong repository để kiểm lại phép tính."),
         ]},
    ]


def hyperlink(paragraph, text, url):
    rel = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    link = OxmlElement("w:hyperlink")
    link.set(qn("r:id"), rel)
    run = OxmlElement("w:r")
    props = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "185EB4")
    props.append(color)
    size = OxmlElement("w:sz")
    size.set(qn("w:val"), "20")
    props.append(size)
    run.append(props)
    value = OxmlElement("w:t")
    value.text = text
    run.append(value)
    link.append(run)
    paragraph._p.append(link)


def document(pages):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin = section.bottom_margin = section.left_margin = section.right_margin = Inches(1)
    for name in ("Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Caption", "Header", "Footer"):
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style.font.color.rgb = RGBColor(0, 0, 0)
        rpr = style.element.get_or_add_rPr()
        for theme in rpr.xpath("./w:rFonts"):
            for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                theme.attrib.pop(qn("w:"+attr), None)
        style.paragraph_format.space_before = Pt(0)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.1
    doc.styles["Normal"].font.size = Pt(12)
    doc.styles["Title"].font.size = Pt(19)
    doc.styles["Heading 1"].font.size = Pt(16)
    doc.styles["Subtitle"].font.size = Pt(11)
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    head = section.header.paragraphs[0]
    head.add_run("MVTec Visual Inspector  -  Kết quả server 08/12/2026").font.size = Pt(9)
    foot = section.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    foot.add_run("Báo cáo kết quả và phân tích kỹ thuật  -  ").font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    foot._p.append(field)
    for index, page in enumerate(pages):
        if index:
            doc.add_page_break()
        doc.add_paragraph(page["title"], "Title" if index == 0 else "Heading 1")
        doc.add_paragraph(page["subtitle"], "Subtitle")
        for kind, value in page["blocks"]:
            if kind in ("p", "note"):
                p = doc.add_paragraph(value)
                if kind == "note":
                    for run in p.runs:
                        run.font.size = Pt(10)
                        run.font.color.rgb = RGBColor.from_string("596575")
            elif kind == "image":
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(5)
                p.add_run().add_picture(str(value), width=Inches(6.5))
            elif kind == "links":
                for text, url in value:
                    p = doc.add_paragraph()
                    p.paragraph_format.space_after = Pt(3)
                    hyperlink(p, text, url)
                    for run in p.runs:
                        run.font.size = Pt(10)
            elif kind == "table":
                headers, rows = value
                table = doc.add_table(rows=1, cols=len(headers))
                table.autofit = False
                proportions = ([1.35, 1.15, 1.15, 1.42, 1.43] if len(headers) == 5 else [1.45, 2.6, 2.45])
                for column, proportion in zip(table.columns, proportions):
                    column.width = Inches(proportion)
                for cell, proportion in zip(table.rows[0].cells, proportions):
                    cell.width = Inches(proportion)
                repeat = OxmlElement("w:tblHeader")
                table.rows[0]._tr.get_or_add_trPr().append(repeat)
                for row_index, values in enumerate([headers, *rows]):
                    cells = table.rows[0].cells if row_index == 0 else table.add_row().cells
                    for col, (cell, text) in enumerate(zip(cells, values)):
                        cell.width = Inches(proportions[col])
                        cell.text = text
                        for paragraph in cell.paragraphs:
                            if col and (len(headers) == 5 or headers[-1] == "Ungated"):
                                paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                            paragraph.paragraph_format.space_after = Pt(4)
                            paragraph.paragraph_format.space_before = Pt(3)
                            paragraph.paragraph_format.line_spacing = 1.02
                            for run in paragraph.runs:
                                run.font.name = "Times New Roman"
                                run.font.size = Pt(10.5)
                                run.bold = row_index == 0
                        props = cell._tc.get_or_add_tcPr()
                        shading = OxmlElement("w:shd")
                        shading.set(qn("w:fill"), "E7EDF4" if row_index == 0 else "F6F8FB" if row_index % 2 == 0 else "FFFFFF")
                        props.append(shading)
                        borders = OxmlElement("w:tcBorders")
                        for edge in ("top", "left", "bottom", "right"):
                            line = OxmlElement("w:"+edge)
                            for attr, val in (("val", "single"), ("sz", "4"), ("color", "D9D9D9")):
                                line.set(qn("w:"+attr), val)
                            borders.append(line)
                        props.append(borders)
                doc.add_paragraph().paragraph_format.space_after = Pt(0)
    path = ROOT / "output/docx/mvtec-server-results-20261208.docx"
    path.parent.mkdir(parents=True, exist_ok=True)
    doc.core_properties.title = "MVTec AD 2: kết quả server và phân tích ungated"
    doc.core_properties.author = "MVTec Visual Inspector"
    doc.core_properties.created = doc.core_properties.modified = datetime.now(timezone.utc)
    doc.save(path)
    return path


def markdown(pages):
    lines = []
    for i, page in enumerate(pages):
        lines.extend([("# " if i == 0 else "## ")+page["title"], "", page["subtitle"], ""])
        for kind, value in page["blocks"]:
            if kind in ("p", "note"):
                lines.extend([value, ""])
            elif kind == "table":
                headers, rows = value
                lines.extend(["| "+" | ".join(headers)+" |", "|"+"---|"*len(headers)])
                lines.extend("| "+" | ".join(row)+" |" for row in rows)
                lines.append("")
            elif kind == "image":
                lines.extend([f"![{page['title']}](figures/{value.name})", ""])
            elif kind == "links":
                lines.extend(f"- [{text}]({url})" for text, url in value)
                lines.append("")
    path = ROOT / "reports/61-ungated-server-results.md"
    path.write_bytes(("\n".join(lines).rstrip()+"\n").encode())
    return path


def dashboard(pages, result):
    parts = []
    for i, page in enumerate(pages):
        section = [f'<section id="s{i}"><h2>{html.escape(page["title"])}</h2><p class="subtitle">{html.escape(page["subtitle"])}</p>']
        for kind, value in page["blocks"]:
            if kind in ("p", "note"):
                section.append(f'<p class="{kind}">{html.escape(value)}</p>')
            elif kind == "image":
                svg = value.with_suffix(".svg").read_text(encoding="utf-8")
                svg = svg[svg.index("<svg"):]
                section.append('<figure>'+svg+'</figure>')
            elif kind == "table":
                headers, rows = value
                section.append('<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in headers)+'</tr></thead><tbody>')
                section.extend('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in row)+'</tr>' for row in rows)
                section.append('</tbody></table></div>')
            elif kind == "links":
                section.append('<ul>'+''.join(f'<li><a href="{html.escape(url)}">{html.escape(text)}</a></li>' for text, url in value)+'</ul>')
        parts.append(''.join(section)+"</section>")
    payload = json.dumps(result["history"], ensure_ascii=False)
    page = """<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MVTec AD 2  -  kết quả server 08/12/2026</title><style>
:root{color-scheme:light;--blue:#185eb4;--ink:#14283f;--muted:#596575}*{box-sizing:border-box}body{margin:0;background:#f3f6fa;color:var(--ink);font:16px/1.6 system-ui,'Segoe UI',sans-serif}header{background:#14283f;color:white;padding:48px max(24px,calc((100vw - 1080px)/2))}header p{color:#d2deef}h1{font-size:clamp(28px,4vw,42px);line-height:1.15;max-width:900px}main{max-width:1128px;margin:auto;padding:24px}section,.explorer{background:white;margin:24px 0;padding:30px 36px;border:1px solid #dce4ee;border-radius:12px}h2{font-size:25px;line-height:1.3;margin:0 0 8px}.subtitle,.note{color:var(--muted)}.note{font-size:14px}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;margin:20px 0}th,td{padding:11px 12px;border-bottom:1px solid #dce4ee;text-align:left;vertical-align:top}th{background:#e7edf4}tr:nth-child(even){background:#f6f8fb}figure{margin:20px 0}figure svg{max-width:100%;height:auto;display:block}a{color:var(--blue)}nav{display:flex;gap:14px;flex-wrap:wrap}nav a{color:#d2deef;font-size:14px}select,button{padding:9px 13px;border:1px solid #a9bbcf;border-radius:6px;background:white;color:var(--ink);font:inherit}.controls{display:flex;gap:16px;flex-wrap:wrap}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:20px}.card{border:1px solid #dce4ee;padding:20px;border-radius:8px}.card strong{font-size:32px;display:block}.tag{font-size:13px;color:#596575}.positive{color:#008276}.negative{color:#ba3340}.print{float:right}@media(max-width:650px){main{padding:12px}section,.explorer{padding:22px 18px}.cards{grid-template-columns:1fr}.print{float:none}}@media print{body{background:white;font-size:11pt}header{padding:0;background:white;color:black}header p,nav a{color:black}main{max-width:none;padding:0}section{border:0;padding:0;margin:0;break-before:page}.explorer,.print,nav{display:none}a{color:black}figure{break-inside:avoid}table{font-size:9pt}h2{font-size:17pt}.note{font-size:9pt}}
</style><header><button class="print" onclick="window.print()">In / Lưu PDF</button><p>MVTec Visual Inspector · Snapshot 08/12/2026</p><h1>AU-PRO tăng 8,50 / 9,59 điểm; SegF1 gần như giữ nguyên</h1><p>LTD-GlobalSum10-Ungated-s0 · sáu chỉ số server đã đối chiếu với API công khai</p><nav>NAVIGATION</nav></header><main><div class="explorer"><h2>So sánh nhanh với v6</h2><p class="note">Đổi metric hoặc split để xem số hiện tại và chênh lệch tuyệt đối. Không có dữ liệu riêng từng nhóm private.</p><div class="controls"><label>Chỉ số <select id="metric"><option value="aupro_005">AU-PRO@0,05</option><option value="segf1">SegF1</option><option value="classf1">ClassF1</option></select></label><label>Split <select id="split"><option value="test_private">private</option><option value="test_private_mixed">private_mixed</option></select></label></div><div class="cards"><div class="card"><span>v6</span><strong id="old"></strong><span class="tag">điểm / 100</span></div><div class="card"><span>Ungated seed0</span><strong id="new"></strong><span class="tag">điểm / 100</span></div><div class="card"><span>Chênh lệch so v6</span><strong id="delta"></strong><span class="tag">điểm tuyệt đối</span></div></div></div>CONTENT</main><script>const scores=PAYLOAD;const f=x=>x.toFixed(2).replace('.',',');function update(){const m=document.getElementById('metric').value,s=document.getElementById('split').value,a=scores.v6[s][m],b=scores['ungated-sum10-seed0'][s][m],d=Math.round((b-a)*100)/100;document.getElementById('old').textContent=f(a);document.getElementById('new').textContent=f(b);const e=document.getElementById('delta');e.textContent=(d>=0?'+':'')+f(d);e.className=d>=0?'positive':'negative'}document.getElementById('metric').addEventListener('change',update);document.getElementById('split').addEventListener('change',update);update();</script></html>"""
    nav = ' '.join(f'<a href="#s{i}">{i+1}. {html.escape(p["title"])}</a>' for i, p in enumerate(pages))
    page = page.replace("NAVIGATION", nav).replace("CONTENT", "".join(parts)).replace("PAYLOAD", payload)
    target = ROOT / "output/html/mvtec-server-results-20261208.html"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(("\n".join(line.rstrip() for line in page.splitlines())+"\n").encode())
    return target


def main():
    result = data()
    images = figures(result)
    pages = content(result, images)
    outputs = [document(pages), markdown(pages), dashboard(pages, result)]
    result["report_sections"] = len(pages)
    result["generated_outputs"] = [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in outputs]
    result["generated_at_asia_saigon"] = datetime.now(timezone(timedelta(hours=7))).isoformat()
    write_json(STUDY / "analysis.json", result)
    print(json.dumps({"passed": True, "public_api_crosscheck": True, "outputs": result["generated_outputs"]}))


if __name__ == "__main__":
    main()
