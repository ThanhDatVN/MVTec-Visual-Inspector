"""Public-only six-category data transport to the owner's existing account4."""
from __future__ import annotations

import argparse
import json
import os
import tarfile
from pathlib import Path

from modal_round14_common import read, sha
from modal_round16_common import CATEGORIES, STUDIES

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "artifacts/modal/round16-assets"
REPORT = STUDIES / "round16-assets"


def pack():
    from modal_public_data import public_files

    p = read(STUDIES / "round3-eight/launch.json")["payload"]
    LOCAL.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    rows = []
    with tarfile.open(LOCAL / "public-data.tar", "w") as tar:
        for cat in CATEGORIES:
            public_files(p["manifests"][cat])
            for r in p["manifests"][cat]["entries"]:
                if r["split"] == "train" and r["id"] not in p["normal_ids"][cat]:
                    continue
                if r["split"] not in ("train", "validation", "test_public"):
                    raise ValueError("private entry in public archive")
                for field, digest in (("id", "sha256"), ("mask", "mask_sha256")):
                    if not r[field]:
                        continue
                    path = ROOT / "data/raw/mvtec_ad2" / r[field]
                    assert sha(path) == r[digest]
                    name = cat + "/data/" + r[field]
                    tar.add(path, arcname=name, recursive=False)
                    rows.append({"path": name, "sha256": r[digest], "bytes": path.stat().st_size})
            print(f"{cat}: public-only bundle packed", flush=True)
    path = LOCAL / "public-data.tar"
    metadata = {"sha256": sha(path), "bytes": path.stat().st_size, "files": rows, "private_files": 0}
    (REPORT / "data.json").write_text(json.dumps(metadata, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(rows), "bytes": metadata["bytes"]}))


def upload():
    import modal

    if os.environ.get("MVI_MODAL_ACCOUNT") != "4":
        raise ValueError("use account4")
    info = read(REPORT / "data.json")
    archive = LOCAL / "public-data.tar"
    assert sha(archive) == info["sha256"]
    volume = modal.Volume.from_name("mvi-research-data")
    remote = "/round16-assets/" + info["sha256"][:20] + ".tar"
    with volume.batch_upload() as batch:
        batch.put_file(archive, remote)
    (REPORT / "transfer.json").write_text(json.dumps({"destination_account": 4, "archive": {"path": "/data" + remote, **info},
        "scope": "Owner local public data to private Modal volume; no private RGB, credentials or raw features"}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"uploaded_bytes": info["bytes"], "public_files": len(info["files"])}))


def remote():
    """Select checksum-pinned official range fetch when local bulk transport stalls."""
    info = read(REPORT / "data.json")
    fetch = read(ROOT / "data/manifests/mvtec_ad2.fetch.json")["archives"]
    pinned = read(STUDIES / "round3-eight/launch.json")["payload"]["manifests"]
    row = {"destination_account": 4, "mode": "official-range", "archive": info,
           "source_archives": {c: {**fetch[c], "url": pinned[c]["source_archive"]["url"]} for c in CATEGORIES},
           "scope": "Same manifest-listed public file bytes; cloud CPU fetches official archives, no private inputs"}
    (REPORT / "transfer.json").write_text(json.dumps(row, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"mode": row["mode"], "public_files": len(info["files"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "upload", "remote"))
    {"pack": pack, "upload": upload, "remote": remote}[parser.parse_args().action]()
