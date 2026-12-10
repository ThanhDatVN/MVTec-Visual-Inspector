"""One capped H100 normal/synthetic mechanism probe; no training or anomaly quality."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_full_common import attempt, reserve
from modal_head_common import fingerprint
from modal_round14_common import read, sha, source_gate

STUDY = "round60-native-mechanism"
ROOT = baseline.REPO / "reports/studies/modal"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def compute(p, directory):
    import cv2
    import numpy as np
    import torch
    import torch.nn.functional as F
    from modal_dinov3_7b_maps import setup
    from modal_round60_probe_core import (
        box_for,
        feature_maps,
        perturb,
        procedural,
        response,
        roi_box,
        sampled_centered,
        variance_diagnostic,
    )
    from PIL import Image

    from inspector.utils.hashing import hash_bytes

    cfg = p["contract"]
    archive = Path("/results" + p["context"]["remote_path"])
    assert sha(archive) == p["context"]["sha256"]
    images = {}
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        assert [m.name for m in members] == [r["id"] for r in p["normals"]]
        for member, row in zip(members, p["normals"]):
            assert member.isfile() and member.size == row["bytes"] and row["split"] == "validation" and row["label"] == 0 and row["mask"] is None
            raw = tar.extractfile(member).read()
            assert hash_bytes(raw) == row["sha256"]
            with Image.open(io.BytesIO(raw)) as image:
                images[row["category"]] = np.asarray(image.convert("RGB"))
    layers, ranks = cfg["layers_zero_based"], cfg["semantic_free"]["ranks"]
    model = setup(p)
    count = 0

    def forward(image):
        nonlocal count
        values, grid = feature_maps(model, image, layers)
        count += 1
        assert count <= cfg["forward_upper_bound"]["total"]
        return values, grid

    shapes = sorted({(a.shape[1], a.shape[0]) for a in images.values()})
    assert len(shapes) == cfg["semantic_free"]["unique_native_geometries"]
    pool = {str(layer): [] for layer in layers}
    heldout = []
    for size in shapes:
        for mode in ("flat", "noise", "blur"):
            values, _ = forward(procedural(size, 0, mode))
            for layer, value in values.items():
                pool[layer].append(sampled_centered(value))
            del values
        values, _ = forward(procedural(size, 1, "blur"))
        heldout.append({layer: sampled_centered(v) for layer, v in values.items()})
        del values
    bases, random_bases, basis_stats = {}, {}, {}
    for layer in pool:
        torch.manual_seed(0)
        x = torch.cat(pool[layer])
        _, singular, v = torch.pca_lowrank(x, q=cfg["semantic_free"]["pca_q"], center=False, niter=cfg["semantic_free"]["pca_iterations"])
        basis = v[:, :max(ranks)].contiguous()
        torch.manual_seed(1000 + int(layer))
        random_basis = torch.linalg.qr(torch.randn(4096, max(ranks), device="cuda"), mode="reduced").Q
        error = float((basis.T @ basis - torch.eye(max(ranks), device="cuda")).abs().max())
        assert error <= cfg["numerical_gates"]["basis_orthogonality_max_absolute_error"]
        bases[layer], random_bases[layer] = basis, random_basis
        basis_stats[layer] = {"orthogonality_error": error, "fit_sample_tokens": len(x),
                              "randomized_singular_values": singular.cpu().tolist(),
                              "heldout": [variance_diagnostic(h[layer], basis, random_basis, ranks) for h in heldout]}
    del pool, heldout
    output = {"semantic_free": basis_stats, "categories": {}}
    for category, image in images.items():
        before, grid = forward(image)
        if not output["categories"]:
            repeat, _ = forward(image)
            repeat_error = max(float((before[layer].float() - repeat[layer].float()).abs().max()) for layer in before)
            assert repeat_error <= cfg["numerical_gates"]["repeat_max_absolute_error"]
            output["warm_repeat_max_absolute_error"] = repeat_error
            del repeat
        row = {"normal": {layer: variance_diagnostic(sampled_centered(v, 512), bases[layer], random_bases[layer], ranks) for layer, v in before.items()},
               "native": [], "roi": []}
        for pos in cfg["positions_fraction_xy"]:
            for side in cfg["sizes_pixels"]:
                box = box_for(image.shape, pos, side)
                after, _ = forward(perturb(image, box))
                row["native"].append({"position": pos, "size": side, "box": box, "layers": response(before, after, grid, box, bases, ranks)})
                del after
        after, _ = forward(np.clip(image.astype(np.float32) * 1.05, 0, 255).astype(np.uint8))
        row["lighting"] = response(before, after, grid, (0, 0, 32, 32), bases, ranks)
        del after
        pos = cfg["positions_fraction_xy"][cfg["roi"]["position_index"]]
        x0, y0, x1, y1 = roi_box(image.shape, pos)
        crop = image[y0:y1, x0:x1]
        for scale in cfg["roi"]["scales"]:
            zoom = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
            local_before, local_grid = forward(zoom)
            drift = {}
            for layer, v in local_before.items():
                full = before[layer].reshape(grid[1], grid[0], 4096)[y0 // 16:y1 // 16, x0 // 16:x1 // 16].float()
                reduced = v.reshape(16, scale, 16, scale, 4096).float().mean((1, 3))
                drift[layer] = float((1 - F.cosine_similarity(full, reduced, dim=-1)).clamp_min(0).mean())
            for side in cfg["sizes_pixels"]:
                box = box_for(image.shape, pos, side)
                local_box = tuple((a - offset) * scale for a, offset in zip(box, (x0, y0, x0, y0)))
                changed = perturb(image, box)[y0:y1, x0:x1]
                after, _ = forward(cv2.resize(changed, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR))
                row["roi"].append({"scale": scale, "size": side, "box": local_box, "origin_xy": [x0, y0],
                                    "normal_context_cosine_drift": drift,
                                    "layers": response(local_before, after, local_grid, local_box, bases, ranks)})
                del after
            del local_before
        output["categories"][category] = row
        baseline.write_json(Path(directory) / "result.json", {**output, "passed": False, "partial": True, "forwards": count})
        baseline.results.commit()
        print(f"{category}: synthetic probe complete, forwards={count}", flush=True)
        del before
    assert count == cfg["forward_upper_bound"]["total"]
    output.update(passed=True, partial=False, forwards=count, private_images_opened=0, public_anomaly_images_opened=0,
                  public_gt_opened=0, trained_models=0, candidate_private_eligibility=False)
    # Reject non-finite summary values rather than allowing JSON NaN.
    json.dumps(output, allow_nan=False)
    return output


@app.function(gpu="H100", cpu=4, memory=65536, timeout=600, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def run(p, directory, hourly):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    source_gate(p)
    reserve(p, directory, [("normal-synthetic-probe", 600, hourly)])
    baseline.write_json(Path(directory) / "calls.json", {})
    status = {"status": "running", "phase": "normal_synthetic_native7b"}
    started = time.perf_counter()
    try:
        result = attempt(p, directory, "normal-synthetic-probe", 600, hourly, lambda: compute(p, directory))
        result["seconds"] = time.perf_counter() - started
        baseline.write_json(Path(directory) / "result.json", result)
        status.update(status="completed", passed=True)
    except Exception as exc:
        status.update(status="failed", error=type(exc).__name__ + ":" + str(exc)[:1200])
    baseline.write_json(Path(directory) / "status.json", status)
    baseline.results.commit()
    return status


@app.local_entrypoint()
def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    name = "configs/experiments/modal/round60-native-mechanism-v1.json"
    cfg = read(baseline.REPO / name)
    assert cfg == json.loads(subprocess.check_output(["git", "show", "HEAD:" + name]))
    assert not (ROOT / STUDY / "launch.json").exists()
    reference = read(ROOT / "round3-eight/launch.json")["payload"]
    normals = []
    for category in cfg["categories"]:
        row = sorted((r for r in reference["manifests"][category]["entries"] if r["split"] == "validation" and not r["label"]), key=lambda r: r["id"])[0]
        assert row["id"] not in reference["normal_ids"][category] and row["mask"] is None
        path = baseline.REPO / "data/raw/mvtec_ad2" / row["id"]
        assert sha(path) == row["sha256"]
        normals.append({**row, "category": category, "bytes": path.stat().st_size})
    context = baseline.REPO / "artifacts/modal" / STUDY / "normal-only.tar"
    context.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(context, "w") as tar:
        for row in normals:
            tar.add(baseline.REPO / "data/raw/mvtec_ad2" / row["id"], arcname=row["id"], recursive=False)
    remote = "/round60-context/" + sha(context)[:24] + "/normal-only.tar"
    workspace = modal.Workspace.from_context()
    gross, rates = float(workspace.billing.summary().metered_cost), workspace.billing.rates()
    hourly = float(rates["gpu_hour_cost_h100"]) + 4 * float(rates["cpu_hour_cost"]) + 64 * float(rates["mem_gib_hour_cost"])
    planned = hourly * 630 / 3600
    upper = gross + cfg["budget_usd"] + sum(cfg["account_future_holds_usd"].values())
    assert planned <= cfg["budget_usd"] and upper <= 30
    apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert not any(int(a["tasks"]) for a in apps if a["description"].startswith("mvi-"))
    names = ("modal_round60_native_mechanism.py", "modal_round60_probe_core.py", "modal_dinov3_7b_maps.py", "modal_full_common.py", "modal_round2_common.py", "modal_round14_common.py", "modal_head_common.py", "modal_baseline.py", "modal_pilot.py")
    p = {"contract": cfg, "normals": normals, "context": {"remote_path": remote, "sha256": sha(context)},
         "prepared": read(ROOT / "round41-mining-private/launch.json")["payload"]["bundles"]["checkpoint"],
         "sources": {n: sha(baseline.REPO / "scripts" / n) for n in names},
         "protocol_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    p["identity"] = fingerprint(p)
    directory = "/results/" + STUDY + "/" + p["identity"][:20]
    with baseline.results.batch_upload() as upload:
        upload.put_file(context, remote)
    job = run.spawn(p, directory, hourly)
    baseline.write_json(ROOT / STUDY / "launch.json", {"remote_directory": directory.removeprefix("/results"), "call_id": job.object_id,
                        "payload": p, "planned_usd": planned, "hourly_usd": hourly,
                        "budget_guard": {"gross_before_usd": gross, "new_cap_usd": cfg["budget_usd"], "future_holds_usd": cfg["account_future_holds_usd"],
                                         "projected_upper_bound_usd": upper, "main_cap_usd": 30}})
    print(json.dumps({"call_id": job.object_id, "planned_usd": planned, "projected_upper_bound_usd": upper, "normal_originals": len(normals)}))
