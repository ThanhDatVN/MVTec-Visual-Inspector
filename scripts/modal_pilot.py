"""M01: CPU preparation, then one bounded GPU pilot at a time.

Run via modal_env.py, for example:
    python scripts/modal_env.py --account 1 -- modal run scripts/modal_pilot.py --action prepare
    python scripts/modal_env.py --account 1 -- modal run scripts/modal_pilot.py --action pilot --gpu L4

Only allowlisted source directories are mounted; .env never reaches a container.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
cache = modal.Volume.from_name("mvi-research-cache", create_if_missing=True, version=2)
data = modal.Volume.from_name("mvi-research-data", create_if_missing=True, version=2)
results = modal.Volume.from_name("mvi-research-results", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.14.0", "torchvision==0.29.0", index_url="https://download.pytorch.org/whl/cu126")
    .pip_install("timm==1.0.30", "numpy==2.4.6", "scipy==1.17.1", "pillow==12.3.0",
                 "pyyaml==6.0.3", "opencv-python-headless==5.0.0.93", "psutil==7.2.2", "pytest==9.1.1")
    .env({"PYTHONPATH": "/workspace/src:/workspace/scripts", "HF_HOME": "/cache/hf",
          "TORCH_HOME": "/cache/torch", "PYTHONUTF8": "1", "OMP_NUM_THREADS": "4"})
    .add_local_dir(REPO / "src", "/workspace/src", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "configs", "/workspace/configs")
    .add_local_dir(REPO / "scripts", "/workspace/scripts", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "tests", "/workspace/tests", ignore=["**/__pycache__/**"])
    .add_local_file(REPO / "pyproject.toml", "/workspace/pyproject.toml")
)
app = modal.App("mvi-modal-pilot", image=image)
mounts = {"/cache": cache, "/data": data, "/results": results}


@app.function(cpu=4, memory=16384, timeout=1200, volumes=mounts, max_containers=1,
              min_containers=0, scaledown_window=2, retries=0)
def prepare() -> dict:
    import subprocess
    import tarfile

    import timm
    import torch
    import torchvision

    from inspector.utils.hashing import hash_file

    os.chdir("/workspace")
    started = time.perf_counter()
    bundle = Path("/data/pilot-data.tar")
    with tarfile.open(bundle) as tar:
        tar.extractall("/data/pilot", filter="data")
    selection = json.loads(Path("/data/pilot/selection.json").read_text())
    for splits in selection["selected"].values():
        for entries in splits.values():
            for entry in entries:
                for path_key, hash_key in (("id", "sha256"), ("mask", "mask_sha256")):
                    if entry[path_key] and hash_file(Path("/data/pilot/data") / entry[path_key]) != entry[hash_key]:
                        raise ValueError("pilot data checksum mismatch")
    test = subprocess.run(["python", "-m", "pytest", "tests/models/test_tiled_knn.py",
                           "tests/test_synthetic_defects.py", "-q"], check=False, text=True,
                          capture_output=True, timeout=120)
    print(test.stdout[-2500:])
    if test.returncode:
        print(test.stderr[-2500:])
        raise RuntimeError("remote CPU model tests failed")
    net = timm.create_model("vit_huge_plus_patch16_dinov3.lvd1689m", pretrained=True, dynamic_img_size=True)
    del net
    net = torchvision.models.wide_resnet50_2(weights="IMAGENET1K_V1")
    del net
    checksums = {p.relative_to("/cache").as_posix(): hash_file(p) for p in Path("/cache").rglob("*")
                 if p.is_file() and p.suffix in (".safetensors", ".pth")}
    record = {"status": "completed", "seconds": time.perf_counter() - started,
              "torch": str(torch.__version__), "timm": str(timm.__version__),
              "selection_hash": selection["selection_hash"], "checkpoint_sha256": checksums,
              "cpu_tests": test.stdout.strip()}
    Path("/results/preparation.json").write_text(json.dumps(record, indent=2))
    cache.commit()
    data.commit()
    results.commit()
    return json.loads(json.dumps(record, default=str))


def _run_pilot(gpu_label: str, tile_batch: int) -> dict:
    import gc
    import platform

    import numpy as np
    import psutil
    import timm
    import torch

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions, evaluate
    from inspector.runner import eval_config_from_config, implementation_id
    from inspector.runner import prepare as resolve
    from inspector.utils.hashing import hash_file, hash_object
    from inspector.utils.seed import seed_everything

    os.chdir("/workspace")
    started = time.perf_counter()
    selection = json.loads(Path("/data/pilot/selection.json").read_text())
    identity = {"stage": "M01", "selection_hash": selection["selection_hash"], "gpu": gpu_label,
                "tile_batch": tile_batch, "implementation_id": implementation_id(),
                "script_hash": hash_file(__file__), "seed": 0}
    job_id = hash_object(identity)[:16]
    directory = Path("/results/pilot") / job_id
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "result.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        if previous.get("status") == "completed":
            return {**previous, "reused": True}
    record = {"job_id": job_id, "identity": identity, "status": "running", "gpu": gpu_label,
              "device": torch.cuda.get_device_name(), "torch": str(torch.__version__), "timm": str(timm.__version__),
              "python": platform.python_version(), "bf16": torch.cuda.is_bf16_supported(), "rows": []}
    marker.write_text(json.dumps(record, indent=2))
    results.commit()
    torch.set_num_threads(4)
    seed_everything(0)
    for cat in selection["config"]["categories"]:
        for method, recipe in (("tiled_knn", "configs/recipes/candidate-v5-component-dinov3hplus.yaml"),
                               ("patchcore", "configs/recipes/candidate-v3-patchcore-1280.yaml")):
            cfg = deep_merge(load_config("configs/data/mvtec_ad2.yaml"), load_config(recipe))
            if method == "tiled_knn":
                cfg["model"]["tile_batch"] = tile_batch
            _, model, indices = resolve(cfg, method=method, category=cat, seed=0,
                                        data_root="/data/pilot/data", role="development")
            # The bundle already contains only the selected images; loading never sees private data.
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            model.fit(indices["train"])
            torch.cuda.synchronize()
            fit_s = time.perf_counter() - t
            test_images = [load_image(s.image_path) for s in indices["test_public"]]
            for image_ in test_images[:2]:
                model.predict_raw(image_)
            timings = []
            for image_ in test_images:
                torch.cuda.synchronize()
                t = time.perf_counter()
                model.predict_raw(image_)
                torch.cuda.synchronize()
                timings.append(time.perf_counter() - t)
            t = time.perf_counter()
            val = SplitPredictions.from_model(model, indices["validation"])
            test = SplitPredictions.from_model(model, indices["test_public"])
            metrics = evaluate(val, test, eval_config_from_config(cfg))
            eval_s = time.perf_counter() - t
            row = {"category": cat, "method": method, "tile_batch": tile_batch if method == "tiled_knn" else None,
                   "fit_seconds": fit_s, "p50_ms": float(np.quantile(timings, .5) * 1000),
                   "p95_ms": float(np.quantile(timings, .95) * 1000), "eval_seconds": eval_s,
                   "image_auroc": metrics["image_auroc"], "aupro_005": metrics["aupro_005"],
                   "segf1_3sigma": metrics["segf1_3sigma"],
                   "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
                   "rss_mb": psutil.Process().memory_info().rss / 2**20,
                   "train": len(indices["train"]), "validation": len(val), "test": len(test),
                   "bank_effective": model.fit_extra().get("bank_effective"),
                   "fit_extra": model.fit_extra()}
            for preds in (val, test):
                preds.save(directory / cat / method, relative_to="/data/pilot/data")
            # Check bank persistence against the same fitted model, without another weight download.
            if method == "tiled_knn":
                state = model.state_dict()
                reference = model.predict_raw(test_images[0]).raw_map
                model.load_state_dict(state)
                row["state_round_trip_max_error"] = float(np.max(np.abs(
                    model.predict_raw(test_images[0]).raw_map - reference)))
            record["rows"].append(row)
            print(json.dumps(row), flush=True)
            marker.write_text(json.dumps(record, indent=2, default=str))
            results.commit()
            del model, val, test, test_images
            gc.collect()
            torch.cuda.empty_cache()
    record.update(status="completed", seconds=time.perf_counter() - started)
    marker.write_text(json.dumps(record, indent=2, default=str))
    results.commit()
    return json.loads(json.dumps(record, default=str))


@app.function(gpu="L4", cpu=4, memory=16384, timeout=600, volumes=mounts,
              max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def pilot_l4(tile_batch: int = 2) -> dict:
    return _run_pilot("L4", tile_batch)


@app.function(gpu="A10", cpu=4, memory=16384, timeout=600, volumes=mounts,
              max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def pilot_a10(tile_batch: int = 2) -> dict:
    return _run_pilot("A10", tile_batch)


@app.function(gpu="L40S", cpu=4, memory=16384, timeout=600, volumes=mounts,
              max_containers=1, min_containers=0, scaledown_window=2, retries=0)
def pilot_l40s(tile_batch: int = 2) -> dict:
    return _run_pilot("L40S", tile_batch)


@app.local_entrypoint()
def main(action: str = "prepare", gpu: str = "L4", tile_batch: int = 2):
    out = REPO / "reports/studies/modal"
    out.mkdir(parents=True, exist_ok=True)
    if action == "prepare":
        bundle = REPO / "artifacts/modal/pilot-data.tar"
        with data.batch_upload(force=True) as batch:
            batch.put_file(bundle, "/pilot-data.tar")
        record = prepare.remote()
        name = "preparation.json"
    elif action == "pilot":
        if gpu not in ("L4", "A10", "L40S") or tile_batch not in (2, 4, 8):
            raise ValueError("pilot accepts only L4/A10/L40S and tile batch 2/4/8")
        rates = modal.Workspace.from_context().billing.rates()
        hourly = float(rates[{"L4": "gpu_hour_cost_l4", "A10": "gpu_hour_cost_a10g",
                              "L40S": "gpu_hour_cost_l40s"}[gpu]])
        hourly += 4 * float(rates["cpu_hour_cost"]) + 16 * float(rates["mem_gib_hour_cost"])
        ledger = REPO / "artifacts/modal/pilot-ledger.jsonl"
        history = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
        # Reserve the full timeout envelope before every call, including failures and retries.
        reserved = hourly * 620 / 3600
        if sum(r["reserved_usd"] for r in history) + reserved > 3.0:
            raise RuntimeError("M01 GPU reservation reached 3 USD; 1 USD remains for CPU/build overhead")
        entry = {"account": os.environ.get("MVI_MODAL_ACCOUNT"), "gpu": gpu, "tile_batch": tile_batch,
                 "reserved_usd": reserved, "hourly_usd": hourly, "started_utc": time.time()}
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        record = {"L4": pilot_l4, "A10": pilot_a10, "L40S": pilot_l40s}[gpu].remote(tile_batch)
        record["hourly_usd"] = hourly
        record["estimated_active_compute_usd"] = record["seconds"] * hourly / 3600
        name = f"pilot-{gpu}-b{tile_batch}.json"
    else:
        raise ValueError("action must be prepare or pilot")
    (out / name).write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"output": name, "status": record["status"], "seconds": record["seconds"]}, indent=2))
