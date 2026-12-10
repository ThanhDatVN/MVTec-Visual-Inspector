"""One-pass, bounded-prefetch packing of closed, SHA-registered inference outputs."""
from __future__ import annotations

import hashlib
import io
import json
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from modal_head_common import fingerprint
from modal_round14_common import read, sha


def pack_records(source, destination, categories, *, field, phase, model_identity):
    source, destination = Path(source).resolve(), Path(destination)
    files, shards, total = {}, {}, 0

    def include(name, *, path=None, body=None, digest=None):
        assert name not in files and (path is None) != (body is None)
        if path is not None:
            path = Path(path)
            assert path.resolve().is_relative_to(source) and path.is_file() and not path.is_symlink()
            size = path.stat().st_size
        else:
            size = len(body)
            digest = hashlib.sha256(body).hexdigest()
        assert 0 < size <= 32 << 20 and digest
        row = {"path": name, "sha256": digest, "bytes": size}
        files[name] = (row, path, body)
        return row

    def encoded(value):
        return (json.dumps(value, indent=2) + "\n").encode()

    for cat in categories:
        doc = read(source / cat / "query.json")
        assert doc["passed"] and doc["model_identity"] == model_identity
        rows, items = [], []
        for record in doc["records"]:
            # The producer's closed query metadata binds this key and SHA to
            # the frozen model/input and already validates shape/numerics.
            assert record["validated"] and record["key"]
            identity = record["id"]
            assert Path(identity).parts[:2] in ([(cat, "test_private"), (cat, "test_private_mixed")] if phase == "private" else [(cat, "test_public")])
            suffix = fingerprint(identity)[:24]
            rel = cat + "/maps/" + suffix + ".npz"
            items.append(include(rel, path=source / record["path"], digest=record["sha256"]))
            row = {**record, "path": rel}
            if record.get("binary"):
                binary = record["binary"]
                name = cat + "/masks/" + suffix + ".png"
                item = include(name, path=source / binary["path"], digest=binary["sha256"])
                items.append(item)
                row["binary"] = {"path": name, "sha256": item["sha256"]}
            rows.append(row)
        assert len({r["id"] for r in rows}) == len(rows)
        total += len(rows)
        metadata = include(cat + "/records.json", body=encoded({"field": field, "phase": phase, "model_identity": model_identity, "records": rows}))
        items.append(metadata)
        shards[cat] = include(cat + "/index.json", body=encoded({"category": cat, "records_file": metadata, "files": items}))
    index = include("index.json", body=encoded({"global_files": [], "categories": shards, "field": field, "phase": phase,
                    "model_identity": model_identity, "images": total, "packing": "single-read-prefetch-v2"}))
    ordered = sorted(files)

    def load(name):
        row, path, body = files[name]
        body = path.read_bytes() if path is not None else body
        assert len(body) == row["bytes"] and hashlib.sha256(body).hexdigest() == row["sha256"], name + ": source checksum mismatch"
        return body

    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "outputs.tar"
    temporary = archive.with_suffix(".partial")
    with ThreadPoolExecutor(max_workers=8) as pool, tarfile.open(temporary, "w", format=tarfile.USTAR_FORMAT) as tar:
        pending = {}
        for start in range(0, min(8, len(ordered))):
            pending[start] = pool.submit(load, ordered[start])
        for i, name in enumerate(ordered):
            body = pending.pop(i).result()
            later = i + 8
            if later < len(ordered):
                pending[later] = pool.submit(load, ordered[later])
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(body), 0o644
            tar.addfile(info, io.BytesIO(body))
            del body
            if i % 1024 == 0:
                print(f"Verified one-pass packing {i + 1}/{len(ordered)}", flush=True)
    temporary.replace(archive)
    return {"passed": True, "archive": {"path": "outputs.tar", "sha256": sha(archive), "bytes": archive.stat().st_size,
                                       "index_sha256": index["sha256"], "files": len(files), "images": total},
            "field": field, "phase": phase, "model_identity": model_identity, "private_gt_opened": 0,
            "packing": "single-read-prefetch-v2", "maximum_prefetch_files": 8, "maximum_file_bytes": 32 << 20}
