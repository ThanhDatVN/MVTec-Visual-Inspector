"""Query only the two normal-qualified nonlinear heads; no training or private data."""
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
from modal_durable_control import DurableControl
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round75-directed-public"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-"+STUDY, image=baseline.image)


def query(cat, p, directory):
    import numpy as np
    import torch
    from modal_context_reconstruction import networks, token_scores
    from modal_dinov3_7b_maps import setup
    from modal_full_protocol import relative_rms
    from modal_local_subspaces import to_quarter
    from modal_round60_probe_core import feature_maps

    from inspector.data.transforms import load_image

    cfg, training, started = p["contract"], p["training_contract"], time.perf_counter()
    parent = Path("/results"+p["normal_parent_directory"])
    normal_path = parent / cat / "normal.json"
    meta = p["normal_parent"]["categories"][cat]
    assert sha(normal_path) == meta["normal_metadata_sha256"]
    normal = read(normal_path)
    assert normal["passed"] and normal["fit"]["passed"]
    weights = Path(normal["fit"]["weights"]["path"])
    assert sha(weights) == normal["fit"]["weights"]["sha256"] == meta["weights"]["sha256"]
    teacher = setup(p)
    nets = {}
    with np.load(weights, allow_pickle=False) as archive:
        for arm in cfg["arms"]:
            net = networks(training["decoder"])["pointwise"].cuda()
            net.load_state_dict({key.removeprefix(arm+"/"): torch.as_tensor(archive[key].copy(), device="cuda") for key in archive.files if key.startswith(arm+"/")}, strict=True)
            nets[arm] = net.eval().requires_grad_(False)
    entries = {r["id"]: r for r in p["manifests"][cat]["entries"]}
    forwards = 0

    def score(ident, split):
        nonlocal forwards
        assert time.perf_counter()-started < cfg["public_seconds"]-30, "Registered public soft deadline"
        entry = entries[ident]
        assert entry["split"] == split
        path = Path(training["data_root"]) / cat / "data" / ident
        assert sha(path) == entry["sha256"]
        image = load_image(path)
        raw, grid = feature_maps(teacher, image, training["teacher_layers"])
        forwards += 1
        native, padded = [image.shape[1], image.shape[0]], [grid[0]*16, grid[1]*16]
        values = {}
        with torch.no_grad():
            target = raw["17"].float()[None]
            for arm, net in nets.items():
                source = raw[str(training["arms"][arm])].float()[None]
                value = token_scores([target, target], net([source, source]))[0]
                values[arm] = to_quarter(value.reshape(grid[1], grid[0]).cpu().numpy(), padded, native)
                assert values[arm].dtype == np.float32 and np.isfinite(values[arm]).all() and np.ptp(values[arm]) > 0
        return values, {"id": ident, "native": native, "padded": padded, "grid": list(grid), "input_sha256": entry["sha256"]}

    replays = []
    for saved in normal["records"][:2]:
        values, _ = score(saved["id"], "validation")
        path = parent / saved["path"]
        assert sha(path) == saved["sha256"]
        with np.load(path, allow_pickle=False) as archive:
            errors = {arm: relative_rms(value, archive[arm]) for arm, value in values.items()}
        assert max(errors.values()) <= cfg["normal_replay_relative_rms_max"]
        replays.append({"id": saved["id"], "relative_rms": errors})
    records, timings = [], []
    for i, ident in enumerate(p["public_order"][cat]):
        tick = time.perf_counter()
        values, row = score(ident, "test_public")
        values = {arm: value/np.float32(normal["scales"][arm]) for arm, value in values.items()}
        path = Path(directory) / cat / "test_public" / (fingerprint(ident)[:24]+".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **values)
        row.update(path=path.relative_to(directory).as_posix(), sha256=sha(path))
        records.append(row)
        timings.append(time.perf_counter()-tick)
        if i % 40 == 0:
            print(f"{cat}: paired nonlinear public {i+1}/{len(p['public_order'][cat])}", flush=True)
    result = {"passed": True, "category": cat, "records": records, "normal_reload_replay": replays, "query_seconds": timings,
              "seconds": time.perf_counter()-started, "forward_count": forwards, "normal_metadata_sha256": meta["normal_metadata_sha256"],
              "weights_sha256": meta["weights"]["sha256"], "public_gt_opened": 0, "private_rgb_opened": 0}
    baseline.write_json(Path(directory) / cat / "query.json", result)
    baseline.results.commit()
    return {"passed": True, "category": cat, "images": len(records)}


@app.function(gpu="H100", cpu=4, memory=65536, timeout=540, volumes=baseline.mounts,
              env={"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, min_containers=0, max_containers=2, scaledown_window=2, retries=0)
def query_worker(cat, p, directory, hourly):
    return attempt(p, directory, cat+"-public", 540, hourly, lambda: query(cat, p, directory))


def package(p, directory):
    categories, paths, metadata = {}, [], {}
    for cat in p["contract"]["categories"]:
        doc = read(Path(directory) / cat / "query.json")
        assert doc["passed"]
        categories[cat] = doc["records"]
        metadata[cat] = {"normal_sha256": doc["normal_metadata_sha256"], "models_sha256": doc["weights_sha256"],
                         "inference_sha256": sha(Path(directory) / cat / "query.json")}
        for row in doc["records"]:
            path = Path(directory) / row["path"]
            assert sha(path) == row["sha256"]
            paths.append(path)
    index = {"payload_identity": p["identity"], "images": sum(map(len, categories.values())), "categories": categories,
             "arms": p["contract"]["arms"], "model_metadata": metadata}
    assert index["images"] == 264
    path = Path(directory) / "index.json"
    baseline.write_json(path, index)
    archive = Path(directory) / "public-maps.tar.gz"
    with tarfile.open(archive, "w:gz", compresslevel=1) as tar:
        for member in [path, *paths]:
            tar.add(member, arcname=member.relative_to(directory).as_posix(), recursive=False)
    assert archive.stat().st_size <= p["contract"]["max_public_archive_bytes"]
    return {"passed": True, "images": 264, "archive": {"path": archive.name, "bytes": archive.stat().st_size, "sha256": sha(archive), "index_sha256": sha(path)},
            "model_metadata": metadata, "private_eligible": False, "public_quality_evaluated": False}


@app.function(cpu=4, memory=16384, timeout=300, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pack_worker(p, directory, hourly):
    return attempt(p, directory, "pack", 300, hourly, lambda: package(p, directory))


@app.function(cpu=.125, memory=512, timeout=10800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    slots = [("controller", 10800, rates["controller"]), ("pack", 300, rates["cpu"])]
    slots += [(cat+"-public", 540, rates["gpu"]) for cat in p["contract"]["categories"]]
    control = DurableControl(directory, policy=p["identity"], seconds=10800, reserve=lambda: reserve(p, directory, slots),
                             commit=baseline.results.commit, verify=lambda: source_gate(p))
    status = {"status": "running", "phase": "public"}
    def get(call, remaining):
        result = modal.FunctionCall.from_id(call).get(timeout=remaining)
        assert result["passed"]
        return result
    try:
        control.run(p["contract"]["categories"], key=str, spawn=lambda cat: query_worker.spawn(cat, p, directory, rates["gpu"]).object_id,
                    get=get, worker_seconds=540, width=2)
        status["phase"] = "pack"
        result = control.run(["pack"], key=str, spawn=lambda _: pack_worker.spawn(p, directory, rates["cpu"]).object_id,
                             get=get, worker_seconds=300, width=1)["pack"]
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__+":"+str(exc)[:1200])
    baseline.results.reload()
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    name = "configs/experiments/modal/round75-directed-public-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:"+name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    stage, old = closed("round74-directed-normal")
    assert stage["result"]["passed"] and not stage["unresolved_started_reservations"]
    parent = read(ROOT / "round74-directed-normal/launch.json")
    legacy = read(ROOT / "round71-public-completion/launch.json")["payload"]["legacy"]
    names = set(old["sources"]) | {"modal_round75_directed_public.py", "research_directed_public.py", "research_native_float32.py", "research_paired_aupro.py"}
    p = {"contract": cfg, "training_contract": old["contract"], "prepared": old["prepared"], "normal_parent": stage["result"],
         "normal_parent_directory": parent["remote_directory"], "normal_parent_result_sha256": sha(ROOT / "round74-directed-normal/result.json"),
         "manifests": legacy["manifests"], "public_order": legacy["public_order"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "linear_control_sha256": sha(ROOT / "round71-public-completion/local-candidates.json"),
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    workspace = modal.Workspace.from_context()
    gross, live = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    upper = gross+sum(cfg[k] for k in ("budget_usd", "egress_hold_usd", "overhead_reserve_usd"))
    assert upper <= 30
    rates = {"gpu": float(live["gpu_hour_cost_h100"])+4*float(live["cpu_hour_cost"])+64*float(live["mem_gib_hour_cost"]),
             "cpu": 4*float(live["cpu_hour_cost"])+16*float(live["mem_gib_hour_cost"]),
             "controller": .125*float(live["cpu_hour_cost"])+.5*float(live["mem_gib_hour_cost"])}
    planned = (2*570*rates["gpu"]+330*rates["cpu"]+10830*rates["controller"])/3600
    assert planned <= cfg["budget_usd"]
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    p["identity"] = fingerprint(p)
    directory = "/results/"+STUDY+"/"+p["identity"][:20]
    job = pipeline.spawn(p, directory, rates)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "rates": rates, "planned_usd": planned, "budget_guard": {"gross_before_usd": gross, "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper}))
