"""Verified cached public maps/masks transport; banks stay on source until needed."""
from __future__ import annotations

import argparse
import json
import os
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
from modal_round14_common import read, sha

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/studies/modal/round16-reference"
LOCAL = ROOT / "artifacts/modal/round16-reference"


def download():
    from report_round11 import closed

    assert os.environ.get("MVI_MODAL_ACCOUNT") == "1"
    stage, _ = closed("round16-reference-recovery")
    assert stage["result"]["passed"] and not stage["unresolved_started_reservations"]
    remote = stage["result"]["reference_directory"]
    volume = modal.Volume.from_name("mvi-research-results")
    LOCAL.mkdir(parents=True, exist_ok=True)
    raw = b"".join(volume.read_file(remote + "/reference.json"))
    reference = json.loads(raw)
    (LOCAL / "reference.json").write_bytes(raw)
    selected = [r for r in reference["files"] if "/banks/" not in r["path"]]
    size = sum(r["bytes"] for r in selected) + len(raw)
    w = modal.Workspace.from_context()
    rate, gross = float(w.billing.rates()["egress_gib_cost"]), float(w.billing.summary().metered_cost)
    estimate = (size + (2 << 20)) / 2**30 * rate
    assert estimate <= .2 and gross + .2 + 2 <= 25

    def fetch(row):
        path = LOCAL / row["path"]
        assert path.resolve().is_relative_to(LOCAL.resolve())
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and sha(path) == row["sha256"]:
            return
        temporary = path.with_name(path.name + ".partial")
        with temporary.open("wb") as f:
            for block in volume.read_file(remote + "/" + row["path"]):
                f.write(block)
        assert temporary.stat().st_size == row["bytes"] and sha(temporary) == row["sha256"]
        temporary.replace(path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, selected))
    REPORT.mkdir(parents=True, exist_ok=True)
    record = {"source_account": 1, "destination_account": 4, "source_directory": remote, "reference_sha256": sha(LOCAL / "reference.json"),
              "selected_blob_bytes": size, "source_total_blob_bytes": reference["total_blob_bytes"], "egress_gib_usd": rate,
              "estimated_egress_usd": estimate, "egress_cap_usd": .2, "source_gross_usd": gross,
              "scope": "Public cached maps and strong masks only; fitted banks remain on source. Estimate excludes small API overhead, not invoice."}
    (REPORT / "source.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"downloaded_public_bytes": size, "files": len(selected), "estimated_egress_usd": estimate}))


def upload():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "4"
    metadata = read(REPORT / "source.json")
    assert sha(LOCAL / "reference.json") == metadata["reference_sha256"]
    reference = read(LOCAL / "reference.json")
    archives = []
    for cat in reference["categories"]:
        path = LOCAL / (cat + ".tar")
        members = [r for r in reference["files"] if r["path"].startswith(cat + "/") and "/banks/" not in r["path"]]
        with tarfile.open(path, "w") as tar:
            for row in members:
                source = LOCAL / row["path"]
                assert sha(source) == row["sha256"]
                tar.add(source, arcname=row["path"], recursive=False)
        assert path.stat().st_size < 1_000_000_000
        archives.append({"category": cat, "filename": path.name, "sha256": sha(path), "bytes": path.stat().st_size})
    remote = "/round16-reference/" + metadata["reference_sha256"][:20]
    volume = modal.Volume.from_name("mvi-research-results")
    with volume.batch_upload() as batch:
        batch.put_file(LOCAL / "reference.json", remote + "/reference.json")
        for row in archives:
            batch.put_file(LOCAL / row["filename"], remote + "/" + row["filename"])
    record = {**metadata, "remote_directory": remote, "archives": archives,
              "scope": "Owner source-account public arrays/masks, via checksum-verified per-category archives, into private account4 volume"}
    (REPORT / "transfer.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"uploaded_archives": len(archives), "bytes": sum(r["bytes"] for r in archives)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("download", "upload"))
    {"download": download, "upload": upload}[parser.parse_args().action]()
