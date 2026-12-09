"""Exact TAR identity, PAX metadata and refusal of changed/unmapped inputs."""
import csv
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

import pytest
from archive_tar_recipe import canonical_path, rebuild, record


def fixture(tmp_path):
    root = tmp_path / "workspace"
    canonical = root / "data/raw/example/train/good/a.bin"
    canonical.parent.mkdir(parents=True)
    content = b"synthetic canonical bytes\x00\xff"
    canonical.write_bytes(content)
    manifest = tmp_path / "canonical.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["original_path", "bytes", "sha256"])
        writer.writeheader()
        writer.writerow({"original_path": canonical.relative_to(root).as_posix(), "bytes": len(content),
                         "sha256": hashlib.sha256(content).hexdigest()})
    archive = tmp_path / "frozen.tar"
    with tarfile.open(archive, "w", format=tarfile.PAX_FORMAT) as tar:
        item = tarfile.TarInfo("archive/data/" + "long-name-" * 20 + ".bin")
        item.size = len(content)
        item.mtime = 12345.125
        item.uid, item.gid = 123, 456
        tar.addfile(item, io.BytesIO(content))
        directory = tarfile.TarInfo("last-empty-directory/")
        directory.type = tarfile.DIRTYPE
        tar.addfile(directory)
    return root, canonical, manifest, archive


def test_frozen_tar_restores_byte_for_byte_with_pax_and_directory_tail(tmp_path):
    root, canonical, manifest, archive = fixture(tmp_path)
    recipe = record(archive, manifest, root)
    assert recipe["canonical_file_count"] == 1
    assert recipe["metadata_bytes"] < recipe["archive_bytes"]
    assert all("base64" not in s for s in recipe["segments"] if s["kind"] == "canonical_file")
    assert rebuild(recipe, root)["passed"]
    restored = tmp_path / "restored.tar"
    assert rebuild(recipe, root, restored)["output_written"]
    assert restored.read_bytes() == archive.read_bytes()
    with pytest.raises(ValueError):
        rebuild(recipe, root, restored)
    canonical.write_bytes(b"changed canonical bytes")
    with pytest.raises(ValueError):
        rebuild(recipe, root)


def test_unmapped_tar_payload_is_never_embedded_in_a_recipe(tmp_path):
    root, _, manifest, _ = fixture(tmp_path)
    archive = tmp_path / "unmapped.tar"
    with tarfile.open(archive, "w") as tar:
        item = tarfile.TarInfo("unknown.bin")
        item.size = 3
        tar.addfile(item, io.BytesIO(b"xyz"))
    with pytest.raises(ValueError):
        record(archive, manifest, root)


@pytest.mark.parametrize("path", [".env", "data/raw/../../.env", "C:/other/data.bin", "data\\raw\\x"])
def test_recipe_cannot_read_outside_canonical_dataset_scope(tmp_path, path):
    with pytest.raises(ValueError):
        canonical_path(tmp_path, path)


def test_explicit_auxiliary_json_preserves_frozen_selection_bytes(tmp_path):
    root, _, manifest, archive = fixture(tmp_path)
    metadata = root / "reports/frozen-selection.json"
    metadata.parent.mkdir()
    metadata.write_bytes(b'{"normal_ids":["example/train/good/a.bin"]}\n')
    with tarfile.open(archive, "a") as tar:
        tar.add(metadata, arcname="selection.json")
    recipe = record(archive, manifest, root, [metadata])
    assert recipe["auxiliary_json_count"] == 1
    assert rebuild(recipe, root)["passed"]
    metadata.write_bytes(b'{"password":"synthetic-forbidden-value"}')
    with pytest.raises(ValueError):
        record(archive, manifest, root, [metadata])


def test_published_recipe_and_auxiliary_bytes_match_frozen_receipt():
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "reports/studies/project-audit-20261209/tar-reconstruction-verification.json").read_text())
    for row in report["archives"]:
        raw = (root / row["recipe"]).read_bytes()
        assert len(raw) == row["recipe_bytes"]
        assert hashlib.sha256(raw).hexdigest() == row["recipe_sha256"]
        for item in json.loads(raw)["segments"]:
            if item["kind"] == "auxiliary_json":
                auxiliary = (root / item["path"]).read_bytes()
                assert len(auxiliary) == item["bytes"]
                assert hashlib.sha256(auxiliary).hexdigest() == item["sha256"]


def test_git_index_preserves_raw_recipe_bytes_across_operating_systems():
    root = Path(__file__).resolve().parents[1]
    if not (root / ".git").exists():
        pytest.skip("Source-archive installation has no Git index")
    folder = root / "reports/studies/project-audit-20261209/tar-recipes"
    for path in folder.glob("*.json"):
        relative = path.relative_to(root).as_posix()
        index = subprocess.check_output(["git", "show", ":" + relative], cwd=root)
        assert hashlib.sha256(index).hexdigest() == hashlib.sha256(path.read_bytes()).hexdigest()
