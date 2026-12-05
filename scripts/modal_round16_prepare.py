"""R49: checksum-only public data preparation, no GPU or public decode."""
from __future__ import annotations

import tarfile
from pathlib import Path

import modal
import modal_baseline as baseline
from modal_round14_common import attempt
from modal_round16_common import launch, run_pipeline, sha

STUDY = "round16-public-warm"
app = modal.App("mvi-" + STUDY, image=baseline.image)


def prepare(p):
    from modal_pilot import cache

    baseline.data.reload()
    cache.reload()
    archive = p["assets"]["archive"]
    names = {r["path"] for r in archive["files"]}
    root = Path(p["data_root"])
    if p["assets"].get("mode") == "official-range":
        from concurrent.futures import ThreadPoolExecutor

        from modal_public_data import RangeReader, extract_public, public_files

        def fetch(cat):
            manifest = {"category": cat, "entries": p["manifests"][cat]["entries"]}
            wanted = public_files(manifest)
            target = root / cat / "data"
            url = p["assets"]["source_archives"][cat]["url"]
            with RangeReader(url, parallel=8) as stream:
                count = extract_public(stream, target, wanted)
            print(f"{cat}: {count} official public files SHA-verified", flush=True)
            return count

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(fetch, p["contract"]["categories"]))
    else:
        assert sha(archive["path"]) == archive["sha256"]
        with tarfile.open(archive["path"]) as tar:
            members = tar.getmembers()
            assert len(members) == len(names) and all(m.isfile() and m.name in names for m in members)
            tar.extractall(root, filter="data")
    assert all(sha(root / r["path"]) == r["sha256"] for r in archive["files"])
    assert sha(p["prepared"]["checkpoint"]) == p["prepared"]["sha256"]
    baseline.data.commit()
    return {"passed": True, "prepared": p["prepared"], "verified_files": len(names), "public_rgb_decoded": 0, "gpu_calls": 0}


@app.function(cpu=4, memory=16384, timeout=1200, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def worker(cat, p, directory, hourly):
    return attempt(p, directory, cat + "-warm", 1200, hourly, lambda: prepare(p))


@app.function(cpu=.125, memory=512, timeout=1800, volumes=baseline.mounts,
              min_containers=0, max_containers=1, scaledown_window=2, retries=0)
def pipeline(p, directory, rates):
    return run_pipeline(p, directory, rates, worker, "warm", gpu=False)


@app.local_entrypoint()
def main():
    launch(STUDY, pipeline, gpu=False)
