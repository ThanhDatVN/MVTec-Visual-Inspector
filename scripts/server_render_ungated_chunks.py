"""Stream the fixed, public-qualified native float16 submission from private component caches."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import Image
from server_selected_recipe import array, pack
from server_ungated_recipe import RECIPE, selected
from server_validate_bundle import finite_float16

from inspector.models.base import postprocess_map
from inspector.utils.hashing import hash_file, hash_object

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def render(output, *, pack_paths=None, checkpoint_root=None, start=0, stop=4090, reuse_checkpoints=None):
    from modal_stage_audit import closed

    output = Path(output).resolve()
    quality_path = STUDIES / "ungated-public-qualification.json"
    quality = json.loads(quality_path.read_text())
    assert quality["passed"] and quality["deployment_seed"] == 0 and quality["selected_recipe"] == RECIPE
    assert quality["seed_confirmation_passed"] and quality["actual_native_public_passed"]
    assert all(hash_file(ROOT / "scripts" / n) == h for n, h in quality["source_sha256"].items())
    source_names = {"base": "round51-proxy-private", "pca": "round41-pca-private", "hm": "round41-mining-private"}
    parts, indices = {}, {}
    for field, source_name in source_names.items():
        stage, source = closed(source_name)
        assert stage["result"]["passed"] and stage["result"]["images"] == 4090
        assert source["model_identity"] == quality["model_identities"][field]
        report = json.loads((STUDIES / f"round44-{field}-private-pack/result.json").read_text())
        path = Path(pack_paths[field]) if pack_paths else ROOT / f"artifacts/modal/output-packs/round44-{field}-private-pack/extracted"
        assert hash_file(path / "index.json") == report["archive"]["index_sha256"]
        parts[field] = pack(path)
        assert parts[field][1]["model_identity"] == source["model_identity"] and parts[field][1]["phase"] == "private"
        indices[field] = report["archive"]
    manifest = ROOT / "artifacts/private-export/input-manifest.json"
    records = json.loads(manifest.read_text())["records"]
    assert len(records) == 4090 and len({r["id"] for r in records}) == 4090
    assert 0 <= start < stop <= len(records)
    lookups = {f: {r["id"]: r for rows in p[2].values() for r in rows} for f, p in parts.items()}
    assert all(set(v) == {r["id"] for r in records} for v in lookups.values())
    tails = {}
    for c, expected in quality["normal_tail_sha256"].items():
        path = STUDIES / "round23-head-pack/staging" / c / "index.json"
        assert hash_file(path) == expected
        tails[c] = json.loads(path.read_text())["tail"]
    cv2.setNumThreads(4)
    environment = {"opencv": cv2.__version__, "numpy": np.__version__, "tifffile": tifffile.__version__}
    identity = hash_object({"private_archives": indices, "quality_sha256": hash_file(quality_path), "input_manifest_sha256": hash_file(manifest),
                            "renderer_sha256": hash_file(__file__), "environment": environment})
    legacy_renderer_sha = hash_file(ROOT / "scripts/server_render_ungated.py")
    legacy_identity = hash_object({"private_archives": indices, "quality_sha256": hash_file(quality_path),
                                   "input_manifest_sha256": hash_file(manifest), "renderer_sha256": legacy_renderer_sha,
                                   "environment": environment})
    legacy_root = Path(reuse_checkpoints) / legacy_identity[:20] if reuse_checkpoints else None
    checkpoint_base = Path(checkpoint_root) if checkpoint_root else ROOT / "artifacts/private-export/render"
    provenance = checkpoint_base / identity[:20]
    provenance.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for i in range(start, stop):
        row = records[i]
        ident, size = row["id"], tuple(row["native"])
        items = {f: v[ident] for f, v in lookups.items()}
        assert all(r["native"] == row["native"] and r["input_sha256"] == row["input_sha256"] for r in items.values())
        map_rel = Path("anomaly_images") / row["category"] / row["split"] / (row["stem"] + ".tiff")
        mask_rel = Path("anomaly_images_thresholded") / row["category"] / row["split"] / (row["stem"] + ".png")
        map_path, mask_path = output / map_rel, output / mask_rel
        marker = provenance / "images" / (hash_object(ident)[:24] + ".json")
        if marker.exists():
            saved = json.loads(marker.read_text())
            assert saved["identity"] == identity and saved["id"] == ident
            assert hash_file(map_path) == saved["map_sha256"] and hash_file(mask_path) == saved["mask_sha256"]
        elif legacy_root is not None and (legacy_root / "images" / marker.name).exists():
            old = json.loads((legacy_root / "images" / marker.name).read_text())
            assert old["identity"] == legacy_identity and old["id"] == ident and old["input_sha256"] == row["input_sha256"]
            assert old["map"] == map_rel.as_posix() and old["mask"] == mask_rel.as_posix()
            assert hash_file(map_path) == old["map_sha256"] and hash_file(mask_path) == old["mask_sha256"]
            saved = {**old, "identity": identity, "reused_from_identity": legacy_identity}
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        else:
            base, pca, hm = [array(parts[f][0], items[f], f) for f in ("base", "pca", "hm")]
            value = selected(base, pca, hm, tails[row["category"]])
            native = finite_float16(postprocess_map(value, input_size=size, native_size=size, sigma=0.))
            assert native.shape == (size[1], size[0])
            binary = items["base"]["binary"]
            source_mask = parts["base"][0] / binary["path"]
            assert hash_file(source_mask) == binary["sha256"]
            with Image.open(source_mask) as image:
                mask = np.asarray(image)
            assert mask.dtype == np.uint8 and mask.shape == native.shape and np.isin(mask, (0, 255)).all()
            map_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = map_path.with_suffix(".partial")
            tifffile.imwrite(temporary, native, compression="zlib", compressionargs={"level": 4}, metadata=None, photometric="minisblack")
            restored = tifffile.imread(temporary)
            assert restored.dtype == np.float16 and np.array_equal(restored, native)
            temporary.replace(map_path)
            shutil.copyfile(source_mask, mask_path)
            saved = {"identity": identity, "id": ident, "map": map_rel.as_posix(), "mask": mask_rel.as_posix(),
                     "map_sha256": hash_file(map_path), "mask_sha256": hash_file(mask_path), "input_sha256": row["input_sha256"]}
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
        rows_out.append(saved)
        if i % 64 == 0:
            print(f"Native float16 TIFF + original binary PNG: {i + 1}/{len(records)}", flush=True)
    if start != 0 or stop != len(records):
        batch = {"passed": True, "identity": identity, "start": start, "stop": stop, "images": stop-start,
                 "reused_previous_renderer": sum("reused_from_identity" in r for r in rows_out)}
        path = provenance / "batches" / f"{start:04d}-{stop:04d}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(batch, indent=2) + "\n", encoding="utf-8")
        return batch
    result = {"passed": True, "identity": identity, "images": 4090, "files": 8180, "submission": str(output), "records": rows_out,
              "public_quality_sha256": hash_file(quality_path), "private_archives": indices, "environment": environment,
              "deployment_seed": 0, "selected_recipe": quality["selected_recipe"], "private_gt_opened": 0,
              "legacy_renderer_sha256": legacy_renderer_sha, "legacy_render_identity": legacy_identity,
              "private_quality_evaluated": False, "official_checker_pending": True, "web_submitted": False}
    (provenance / "provenance.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"images": 4090, "files": 8180, "submission": str(output), "provenance": str(provenance / "provenance.json")}))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(args.output)
