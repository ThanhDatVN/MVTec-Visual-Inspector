"""Pack only SHA-registered inference records into an exact indexed tar."""
from __future__ import annotations

import tarfile
from pathlib import Path

from modal_round14_common import read, sha


def pack_records(source, destination, categories, *, field, phase, model_identity):
    import modal_baseline as baseline
    from modal_head_common import verified

    from inspector.utils.hashing import hash_object

    source, destination = Path(source), Path(destination)
    staging = destination / "staging"
    files = {}
    category_rows = {}
    images = 0

    def add(name, path, digest=None):
        assert name not in files and path.is_file() and not path.is_symlink()
        actual = sha(path)
        assert digest is None or actual == digest
        files[name] = path
        return {"path": name, "sha256": actual, "bytes": path.stat().st_size}

    for cat in categories:
        doc = read(source / cat / "query.json")
        assert doc["passed"] and doc["model_identity"] == model_identity
        rows, items = [], []
        for record in doc["records"]:
            assert verified(source / record["path"], record["key"])
            split = Path(record["id"]).parts[1]
            assert split in (("test_private", "test_private_mixed") if phase == "private" else ("test_public",))
            suffix = hash_object(record["id"])[:24]
            path = cat + "/maps/" + suffix + ".npz"
            items.append(add(path, source / record["path"], record["sha256"]))
            row = {**record, "path": path}
            if record.get("binary"):
                name = cat + "/masks/" + suffix + ".png"
                item = add(name, source / record["binary"]["path"], record["binary"]["sha256"])
                items.append(item)
                row["binary"] = {"path": name, "sha256": item["sha256"]}
            rows.append(row)
        images += len(rows)
        record_path = staging / cat / "records.json"
        baseline.write_json(record_path, {"field": field, "phase": phase, "model_identity": model_identity, "records": rows})
        records = add(cat + "/records.json", record_path)
        items.append(records)
        index_path = staging / cat / "index.json"
        baseline.write_json(index_path, {"category": cat, "records_file": records, "files": items})
        category_rows[cat] = add(cat + "/index.json", index_path)
    index = staging / "index.json"
    baseline.write_json(index, {"global_files": [], "categories": category_rows, "field": field, "phase": phase,
                               "model_identity": model_identity, "images": images})
    add("index.json", index)
    archive = destination / "outputs.tar"
    temporary = archive.with_suffix(".tar.partial")
    with tarfile.open(temporary, "w") as tar:
        for name, path in sorted(files.items()):
            tar.add(path, arcname=name, recursive=False)
    temporary.replace(archive)
    return {"passed": True, "archive": {"path": "outputs.tar", "sha256": sha(archive), "bytes": archive.stat().st_size,
                                       "index_sha256": sha(index), "files": len(files), "images": images},
            "field": field, "phase": phase, "model_identity": model_identity, "private_gt_opened": 0}
