"""Transfer private B-only arrays between the owner's selected Modal accounts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "artifacts/modal/round10-b-reference"
REPORT = ROOT / "reports/studies/modal/round10-b-reference"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def download():
    import modal
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    folder = ROOT / "reports/studies/modal/round10-b-export"
    final = read(folder / "final-billing-and-apps.json")
    assert final["root_call"]["status"] == "completed" and all(final["source_checks"].values())
    # app list includes only recently stopped apps; query the owned ID as well.
    app_id = final["shutdown"]["app_id"]
    info = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "info", app_id, "--json"], text=True))
    visible = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
    assert info["app_id"] == app_id and info["lifecycle"]["state"] == "stopped"
    assert all(int(a["tasks"]) == 0 for a in visible if a["description"].startswith("mvi-"))
    assert all(int(a["tasks"]) == 0 for a in final["apps"])
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "source-lifecycle.json").write_text(json.dumps({
        "captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": 1, "owned_app_info": info,
        "visible_apps": visible, "visible_active_mvi_tasks": 0,
        "scope": "Direct owned-ID lifecycle confirms stopped even when the historical app is absent from recent-app listing. No task count is invented for an absent row."
    }, indent=2) + "\n", encoding="utf-8")
    remote = read(folder / "launch.json")["remote_directory"]
    manifest = read(folder / "reference.json")
    volume = modal.Volume.from_name("mvi-research-results")

    def fetch(row):
        target = LOCAL / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or sha(target) != row["sha256"]:
            temp = target.with_suffix(".partial")
            with temp.open("wb") as stream:
                for block in volume.read_file(remote + "/" + row["path"]):
                    stream.write(block)
            assert sha(temp) == row["sha256"]
            temp.replace(target)
        marker = target.with_suffix(".json")
        marker.write_bytes(b"".join(volume.read_file(remote + "/" + str(Path(row["path"]).with_suffix(".json")).replace("\\", "/"))))
        assert read(marker) == {"cache_key": row["key"], "sha256": row["sha256"]}
        return row["bytes"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        count = sum(pool.map(fetch, [r for c in manifest["categories"].values() for r in c["records"]]))
    print(json.dumps({"downloaded_bytes": count}))


def prepare():
    import numpy as np
    manifest = read(ROOT / "reports/studies/modal/round10-b-export/reference.json")
    for cat in manifest["categories"].values():
        for row in cat["records"]:
            path = LOCAL / row["path"]
            assert sha(path) == row["sha256"]
            with np.load(path, allow_pickle=False) as z:
                assert z.files == ["control"]
                b = z["control"]
            assert b.dtype.str == row["dtype"] and list(b.shape) == row["shape"]
            assert hashlib.sha256(b.tobytes(order="C")).hexdigest() == row["array_sha256"]
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "reference.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"all_array_sha_dtype_shape_checked": True}))


def upload():
    import modal
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "3"
    manifest = read(REPORT / "reference.json")
    remote = "/round10-b-reference/" + sha(REPORT / "reference.json")[:20]
    volume = modal.Volume.from_name("mvi-research-results")
    try:
        existing = json.loads(b"".join(volume.read_file(remote + "/reference.json")))
    except FileNotFoundError:
        existing = None
    if existing is None:
        with volume.batch_upload() as batch:
            for cat in manifest["categories"].values():
                for row in cat["records"]:
                    path = LOCAL / row["path"]
                    assert sha(path) == row["sha256"]
                    batch.put_file(path, remote + "/" + row["path"])
                    batch.put_file(path.with_suffix(".json"), remote + "/" + str(Path(row["path"]).with_suffix(".json")).replace("\\", "/"))
            batch.put_file(REPORT / "reference.json", remote + "/reference.json")
    assert json.loads(b"".join(volume.read_file(remote + "/reference.json"))) == manifest
    receipt = {"source_account": 1, "destination_account": 3, "remote_directory": remote,
               "reference_sha256": sha(REPORT / "reference.json"), "reference": manifest,
               "scope": "Private B-only derived scores. Per-array readback verified locally; destination worker verifies every NPZ/marker/array. No RGB/GT/credentials."}
    (REPORT / "transfer.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"uploaded": remote}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "prepare", "upload"))
    {"download": download, "prepare": prepare, "upload": upload}[parser.parse_args().action]()
