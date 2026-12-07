import hashlib
import io
import json
import tarfile

import pytest
from modal_bundle_io import safe_relative, unpack_indexed


def bundle(tmp_path, *, extra=None, corrupt=False):
    bodies = {"can/weights.npz": b"frozen bytes"}

    def row(name):
        return {"path": name, "sha256": hashlib.sha256(bodies[name]).hexdigest(), "bytes": len(bodies[name])}

    bodies["can/index.json"] = json.dumps({"category": "can", "files": [row("can/weights.npz")]}).encode()
    bodies["index.json"] = json.dumps({"categories": {"can": row("can/index.json")}, "global_files": []}).encode()
    digest = hashlib.sha256(bodies["index.json"]).hexdigest()
    if corrupt:
        bodies["can/weights.npz"] = b"mutated data"
    path = tmp_path / "bundle.tar"
    with tarfile.open(path, "w") as tar:
        for name, body in bodies.items():
            member = tarfile.TarInfo(name)
            member.size = len(body)
            tar.addfile(member, io.BytesIO(body))
        if extra is not None:
            tar.addfile(tarfile.TarInfo(extra))
    return path, digest


def test_exact_index_and_readback(tmp_path):
    path, digest = bundle(tmp_path)
    root = unpack_indexed(path, tmp_path / "out", digest)
    assert set(root["categories"]) == {"can"}
    assert (tmp_path / "out/can/weights.npz").read_bytes() == b"frozen bytes"


@pytest.mark.parametrize("extra", ["can/weights.npz", "unindexed", "../escape"])
def test_unindexed_duplicate_or_escape_rejected(tmp_path, extra):
    path, digest = bundle(tmp_path, extra=extra)
    with pytest.raises(ValueError):
        unpack_indexed(path, tmp_path / "out", digest)


def test_mutated_member_rejected(tmp_path):
    path, digest = bundle(tmp_path, corrupt=True)
    with pytest.raises(ValueError, match="SHA mismatch"):
        unpack_indexed(path, tmp_path / "out", digest)


@pytest.mark.parametrize("name", ["/absolute", "a/../b", "a\\b", "./a", "a//b"])
def test_only_canonical_relative_paths(name):
    with pytest.raises(ValueError):
        safe_relative(name)
