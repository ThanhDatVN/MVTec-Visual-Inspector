"""Restore only exact registered metadata, public score fixtures and official checker dependencies."""
from __future__ import annotations

import tarfile
from pathlib import Path

from modal_bundle_io import safe_relative

from inspector.utils.hashing import hash_file


def allowed(name):
    safe_relative(name)
    official = "artifacts/research/official-code-utils/MVTecAD2_public_code_utils/"
    return ((name.startswith("reports/studies/modal/") and name.endswith(".json"))
            or name == "artifacts/private-export/input-manifest.json"
            or (name.startswith("artifacts/private-export/native-render-fixtures/") and name.endswith((".json", ".npz")))
            or name == "artifacts/runtime/wheels/tifffile-2026.3.3-py3-none-any.whl"
            or name in (official + "utils.py", official + "check_and_prepare_data_for_upload.py"))


def restore(archive, destination, files):
    root = Path(destination).resolve()
    expected = {r["path"]: r for r in files}
    assert len(expected) == len(files) and all(allowed(n) for n in expected)
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        assert len(members) == len(expected) and {m.name for m in members} == set(expected) and all(m.isfile() for m in members)
        for member in members:
            row = expected[member.name]
            assert member.size == row["bytes"]
            target = root / member.name
            assert target.resolve().is_relative_to(root) and not target.is_symlink()
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".partial")
            with tar.extractfile(member) as source, temporary.open("wb") as stream:
                while block := source.read(4 << 20):
                    stream.write(block)
            assert hash_file(temporary) == row["sha256"]
            temporary.replace(target)
    return len(expected)
