"""Persist the unsaved M02 mask CNN bank, locking normals before raw-map replay."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_head_common import fingerprint, save_npz
from modal_round2_common import frozen_baseline_paths
from modal_round4_common import attempt, reserve_slots
from modal_round14_common import read, sha

STUDY = "round20-mask-bank-recovery"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def rebuild(cat, p, directory):
    import time

    import numpy as np
    import torch

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import load_image
    from inspector.evaluate import SplitPredictions
    from inspector.runner import prepare
    from inspector.utils.seed import seed_everything

    os.chdir("/workspace")
    baseline.data.reload()
    base, manifest, _, frozen = frozen_baseline_paths(cat, p["controls"][cat])
    torch.set_num_threads(4)
    assert "A10" in torch.cuda.get_device_name()
    seed_everything(p["contract"]["seed"])
    cfg = deep_merge(load_config("configs/data/mvtec_ad2.yaml"), load_config(p["contract"]["recipe"]))
    _, model, index = prepare(cfg, method="patchcore", category=cat, seed=0, data_root=str(base / "data"), role="development")
    assert all(s.is_normal for s in index["train"])
    started = time.perf_counter()
    model.fit(index["train"])
    fit_seconds = time.perf_counter() - started
    state = model.state_dict()
    folder = Path(directory) / cat
    path = folder / "bank.npz"
    key = fingerprint({"policy": p["identity"], "category": cat, "manifest": manifest["manifest_hash"]})
    save_npz(path, {n: state[n] for n in ("memory_bank", "bank_sources", "grid")}, key)
    locked = {"key": key, "sha256": sha(path), "hparams": state["hparams"], "transform": state["transform"], "stats": state["stats"],
              "fit_seconds": fit_seconds, "train_ids": [s.rel_id(base / "data") for s in index["train"]], "public_queries_before_lock": 0,
              "backend": {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda}}
    baseline.write_json(folder / "bank-metadata.json", locked)
    baseline.results.commit()
    # Exercise disk restore as well as the original in-memory bank before replay.
    with np.load(path, allow_pickle=False) as z:
        restored = {n: z[n].copy() for n in ("memory_bank", "bank_sources", "grid")}
    restored.update({n: state[n] for n in ("hparams", "transform", "stats")})
    model.load_state_dict(restored)
    rows, passed = {}, True
    for split in ("validation", "test_public"):
        old = SplitPredictions.load(frozen / "patchcore", split, root=base / "data")
        samples = {s.rel_id(base / "data"): s for s in index[split]}
        assert set(samples) == set(old.ids)
        unequal, maximum = [], 0.
        for i, (identity, expected) in enumerate(zip(old.ids, old.raw_maps)):
            prediction = model.predict_raw(load_image(samples[identity].image_path))
            actual = prediction.raw_map.astype(np.float16)
            expected = expected.astype(np.float16)
            assert actual.shape == expected.shape and np.isfinite(actual).all()
            maximum = max(maximum, float(np.max(np.abs(actual.astype(np.float32) - expected.astype(np.float32)))))
            if not np.array_equal(actual, expected):
                unequal.append(identity)
            if i % 60 == 0:
                print(f"{cat}/{split}: locked CNN bank replay {i + 1}/{len(old.ids)}", flush=True)
        rows[split] = {"images": len(old.ids), "unequal_originals": unequal, "maximum_float16_raw_error": maximum,
                       "all_raw_maps_bit_equal": not unequal}
        passed = passed and not unequal
    assert sha(path) == locked["sha256"]
    result = {"passed": bool(passed), "bank_sha256": locked["sha256"], "raw_replay": rows,
              "checkpoint_locked_before_queries": True, "optimizer_steps": 0, "private_rgb_opened": 0,
              "public_gt_opened": 0, "historical_rice_reproduction_gate": "FAIL unchanged"}
    baseline.write_json(folder / "replay.json", result)
    baseline.results.commit()
    return result


@app.function(gpu="A10", cpu=4, memory=32768, timeout=900, volumes=baseline.mounts,
              min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-rebuild", 900, hourly, lambda: rebuild(cat, p, directory))


@app.function(cpu=.125, memory=512, timeout=7200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    slots = [("controller", 7200, rates["controller"])] + [(c + "-rebuild", 900, rates["gpu"]) for c in p["contract"]["categories"]]
    reserve_slots(p, directory, slots)
    status, calls, rows = {"status": "running", "phase": "rebuild_and_raw_replay"}, {}, {}

    def persist():
        baseline.write_json(Path(directory) / "status.json", status)
        baseline.write_json(Path(directory) / "calls.json", calls)
        baseline.results.commit()

    try:
        cats = p["contract"]["categories"]
        for start in range(0, len(cats), 2):
            jobs = {c: worker.spawn(c, p, directory, rates["gpu"]) for c in cats[start:start + 2]}
            calls.update({c + "-rebuild": job.object_id for c, job in jobs.items()})
            persist()
            errors = []
            for cat, job in jobs.items():
                try:
                    rows[cat] = job.get()
                except Exception as exc:
                    errors.append(cat + ":" + type(exc).__name__ + ":" + str(exc)[:700])
            baseline.results.reload()
            if errors or not all(r["passed"] for r in rows.values()):
                raise RuntimeError("; ".join(errors) or "Raw bank replay mismatch; no refit or tuning")
        baseline.write_json(Path(directory) / "result.json", {"passed": True, "categories": rows,
                            "private_inference": False, "production_promotion": False})
        status.update(status="completed", phase="result", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1600])
    persist()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    parent, _ = closed("round16-reference-recovery")
    assert parent["result"]["passed"] and not parent["unresolved_started_reservations"]
    cfg = read(baseline.REPO / "configs/experiments/modal/round20-mask-bank-recovery-v1.json")
    source = read(ROOT / "round16-reference-export/launch.json")["payload"]
    p = {"contract": cfg, "controls": source["controls"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in ("modal_round20_mask_banks.py", "modal_round4_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py", "modal_pilot.py")}}
    w = modal.Workspace.from_context()
    gross, live = float(w.billing.summary().metered_cost), w.billing.rates()
    assert gross + cfg["budget_usd"] + cfg["future_transfer_and_pack_cap_usd"] + 2 <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    rates = {"gpu": float(live["gpu_hour_cost_a10g"]) + 4 * float(live["cpu_hour_cost"]) + 32 * float(live["mem_gib_hour_cost"]),
             "controller": .125 * float(live["cpu_hour_cost"]) + .5 * float(live["mem_gib_hour_cost"])}
    planned = (7440 * rates["gpu"] + 7230 * rates["controller"]) / 3600
    assert planned <= cfg["budget_usd"] and not (ROOT / STUDY / "launch.json").exists()
    name = "configs/experiments/modal/round20-mask-bank-recovery-v1.json"
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    p["protocol_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"],
                                         "future_transfer_and_pack_cap_usd": cfg["future_transfer_and_pack_cap_usd"], "reserve_usd": 2, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned}))
