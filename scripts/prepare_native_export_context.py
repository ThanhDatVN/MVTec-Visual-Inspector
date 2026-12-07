"""Make an ignored exact-byte CPU export context after all private parents finish."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
from modal_export_context import allowed
from modal_stage_audit import closed
from server_selected_recipe import array, pack, selected
from server_validate_bundle import finite_float16

from inspector.models.base import postprocess_map
from inspector.utils.hashing import hash_bytes, hash_file

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def public_fixtures(quality):
    assert quality["passed"]
    parts = {f: pack(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    fixtures = []
    fixture_root = ROOT / "artifacts/private-export/native-render-fixtures"
    fixture_root.mkdir(parents=True, exist_ok=True)
    paths = []
    for c in quality["categories"]:
        tail_path = STUDIES / "round23-head-pack/staging" / c / "index.json"
        assert hash_file(tail_path) == quality["normal_tail_sha256"][c]
        tail = json.loads(tail_path.read_text())["tail"]
        values, row = {}, None
        for f, (root, _, records) in parts.items():
            item = records[c][0]
            assert row is None or item["id"] == row["id"]
            row = item
            values[f] = array(root, item, f)
        value = finite_float16(postprocess_map(selected(values["base"], values["pca"], values["hm"], tail),
                                             input_size=tuple(row["native"]), native_size=tuple(row["native"]), sigma=0.))
        path = fixture_root / (c + ".npz")
        np.savez_compressed(path, **values)
        fixtures.append({"category": c, "id": row["id"], "native": row["native"], "path": path.relative_to(ROOT).as_posix(),
                         "sha256": hash_file(path), "native_float16_bytes_sha256": hash_bytes(value.tobytes()), "tail": tail})
        paths.extend([tail_path, path])
    fixture_path = fixture_root / "fixtures.json"
    fixture_path.write_text(json.dumps(fixtures, indent=2) + "\n", encoding="utf-8")
    paths.append(fixture_path)
    return paths, fixtures


def main():
    quality_path = STUDIES / "full-deployment-public-quality.json"
    quality = json.loads(quality_path.read_text())
    paths, fixtures = public_fixtures(quality)
    paths.extend([quality_path, ROOT / "artifacts/private-export/input-manifest.json"])
    for study in ("round51-proxy-private", "round41-pca-private", "round41-mining-private"):
        report, _ = closed(study)
        assert report["result"]["passed"] and report["result"]["images"] == 4090
        folder = STUDIES / study
        names = ["launch.json", "final-billing-and-apps.json", "budget-ledger.json", "calls.json", "result.json"]
        names.append("closeout.json" if (folder / "closeout.json").exists() else "owned-closeout.json")
        paths.extend(folder / n for n in names)
    for f in ("base", "pca", "hm"):
        path = STUDIES / f"round44-{f}-private-pack/result.json"
        assert json.loads(path.read_text())["passed"]
        paths.append(path)
    tools = ROOT / "artifacts/research/official-code-utils/MVTecAD2_public_code_utils"
    paths.extend(tools / n for n in ("utils.py", "check_and_prepare_data_for_upload.py"))
    paths.append(ROOT / "artifacts/runtime/wheels/tifffile-2026.3.3-py3-none-any.whl")
    files = [{"path": p.relative_to(ROOT).as_posix(), "bytes": p.stat().st_size, "sha256": hash_file(p)} for p in paths]
    assert len({r["path"] for r in files}) == len(files) and all(allowed(r["path"]) for r in files)
    archive = ROOT / "artifacts/private-export/native-export-context.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for p in paths:
            tar.add(p, arcname=p.relative_to(ROOT).as_posix(), recursive=False)
    report = {"archive": str(archive.relative_to(ROOT)), "sha256": hash_file(archive), "bytes": archive.stat().st_size,
              "files": files, "public_quality_sha256": hash_file(quality_path), "private_gt_included": False,
              "public_native_fixture_categories": len(fixtures)}
    (ROOT / "artifacts/private-export/native-export-context.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}))


if __name__ == "__main__":
    main()
