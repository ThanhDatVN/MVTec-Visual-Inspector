"""CPU timing and cross-platform native fixture parity before private archive export."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_envelope_budget import projected
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

ROOT = baseline.REPO / "reports/studies/modal"
STUDY = "round58-native-profile"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, directory):
    import importlib.util

    import cv2
    import numpy as np
    from modal_export_context import restore
    from PIL import Image

    from inspector.utils.hashing import hash_bytes

    context = Path("/results" + p["context"]["remote_path"])
    assert sha(context) == p["context"]["sha256"]
    restore(context, "/workspace", p["context"]["files"])
    wheel = "/workspace/artifacts/runtime/wheels/tifffile-2026.3.3-py3-none-any.whl"
    installed = subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", wheel], capture_output=True, text=True, timeout=180)
    assert installed.returncode == 0, installed.stderr[-1000:]
    import tifffile
    from server_selected_recipe import selected
    from server_validate_bundle import finite_float16, validate

    from inspector.models.base import postprocess_map

    assert tifffile.__version__ == "2026.3.3"
    cv2.setNumThreads(4)
    fixtures = read(Path("/workspace/artifacts/private-export/native-render-fixtures/fixtures.json"))
    assert len(fixtures) == 8
    output = Path(directory) / "public-synthetic-mask-fixture"
    rows, records, maps, masks = [], [], [], []
    for item in fixtures:
        source = Path("/workspace") / item["path"]
        assert sha(source) == item["sha256"]
        with np.load(source, allow_pickle=False) as z:
            values = [z[f].copy() for f in ("base", "pca", "hm")]
        size = tuple(item["native"])
        timings = []
        path = output / "anomaly_images" / item["category"] / "test_public/fixture.tiff"
        path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(p["contract"]["repeats"]):
            tick = time.perf_counter()
            native = finite_float16(postprocess_map(selected(*values, item["tail"]), input_size=size, native_size=size, sigma=0.))
            assert hash_bytes(native.tobytes()) == item["native_float16_bytes_sha256"]
            tifffile.imwrite(path, native, compression="zlib", compressionargs={"level": 4}, metadata=None, photometric="minisblack")
            actual = tifffile.imread(path)
            assert actual.dtype == np.float16 and np.array_equal(actual, native)
            timings.append(time.perf_counter() - tick)
        mask = output / "anomaly_images_thresholded" / item["category"] / "test_public/fixture.png"
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros(native.shape, np.uint8)).save(mask)
        rows.append({"category": item["category"], "native": item["native"], "native_bit_equal": True,
                     "render_write_readback_seconds": timings, "tiff_bytes": path.stat().st_size})
        records.append({"id": item["category"] + "/test_public/fixture.png", "category": item["category"],
                        "split": "test_public", "stem": "fixture", "native": item["native"]})
        maps.append(path)
        masks.append(mask)
    tick = time.perf_counter()
    validation = validate(output, records)
    strict_seconds = time.perf_counter() - tick
    spec = importlib.util.spec_from_file_location("official_profile_utils", "/workspace/artifacts/research/official-code-utils/MVTecAD2_public_code_utils/utils.py")
    utility = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(utility)
    tick = time.perf_counter()
    utility.check_images(maps, thresholded=False)
    utility.check_images(masks, thresholded=True)
    official_seconds = time.perf_counter() - tick
    archive = Path(directory) / "profile-fixture.tar.gz"
    tick = time.perf_counter()
    with tarfile.open(archive, "w:gz") as tar:
        for path in maps + masks:
            tar.add(path, arcname=path.relative_to(output).as_posix())
    compress_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            assert member.isfile()
            with tar.extractfile(member) as source:
                assert hash_bytes(source.read()) == validation["sha256"][member.name]
    read_seconds = time.perf_counter() - tick
    return {"passed": True, "public_native_fixtures_bit_equal": 8, "rows": rows, "strict_validation_seconds": strict_seconds,
            "official_image_encoding_check_seconds": official_seconds, "gzip_archive_seconds": compress_seconds,
            "archive_readback_seconds": read_seconds, "archive_bytes": archive.stat().st_size,
            "private_images_opened": 0, "private_quality_evaluated": False, "real_submission": False,
            "masks": "Synthetic zero masks for timing only; original public maps, not full official layout qualification"}


@app.function(cpu=4, memory=16384, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    source_gate(p)
    reserve(p, directory, [("native-profile", 600, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "public_native_cpu_profile"}
    try:
        result = attempt(p, directory, "native-profile", 600, hourly, lambda: compute(p, directory))
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from prepare_native_export_context import public_fixtures

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    name = "configs/experiments/modal/round58-native-profile-v1.json"
    cfg = read(baseline.REPO / name)
    quality = read(ROOT / "full-deployment-public-quality.json")
    paths, _ = public_fixtures(quality)
    paths += [baseline.REPO / "artifacts/runtime/wheels/tifffile-2026.3.3-py3-none-any.whl",
              baseline.REPO / "artifacts/research/official-code-utils/MVTecAD2_public_code_utils/utils.py"]
    context = baseline.REPO / "artifacts/private-export/native-profile-context.tar.gz"
    files = [{"path": p.relative_to(baseline.REPO).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)} for p in paths]
    with tarfile.open(context, "w:gz") as tar:
        for path in paths:
            tar.add(path, arcname=path.relative_to(baseline.REPO).as_posix(), recursive=False)
    context_remote = "/round58-context/" + sha(context)[:24] + "/context.tar.gz"
    workspace = modal.Workspace.from_context()
    gross, rates = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    envelope = projected(5, gross, .1 + .7)
    assert envelope["projected_upper_bound_usd"] <= 30
    hourly = 4 * float(rates["cpu_hour_cost"]) + 16 * float(rates["mem_gib_hour_cost"])
    assert 630 * hourly / 3600 <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    assert not (ROOT / STUDY / "launch.json").exists()
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p = {"contract": cfg, "context": {"remote_path": context_remote, "sha256": sha(context), "files": files},
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round58_native_profile.py", "modal_export_context.py", "modal_bundle_io.py",
                     "server_selected_recipe.py", "server_validate_bundle.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py",
                     "modal_head_common.py", "modal_baseline.py")},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    with baseline.results.batch_upload() as upload:
        upload.put_file(context, context_remote)
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": 630 * hourly / 3600,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": .1, "future_native_export_hold_usd": .7,
                                         "cumulative_envelope": envelope, "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": 630 * hourly / 3600, "private_images_opened": 0}))
