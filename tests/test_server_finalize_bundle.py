"""Archive content and invocation checks; fake checker does not claim MVTec approval."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
SPEC = importlib.util.spec_from_file_location("finalize_bundle", ROOT / "scripts/server_finalize_bundle.py")
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def setup_bundle(tmp_path, monkeypatch, *, corrupt=False):
    tifffile = pytest.importorskip("tifffile")
    submission = tmp_path / "submission with spaces"
    m = submission / "anomaly_images/can/test_private/001.tiff"
    b = submission / "anomaly_images_thresholded/can/test_private/001.png"
    m.parent.mkdir(parents=True)
    b.parent.mkdir(parents=True)
    tifffile.imwrite(m, np.ones((2, 3), np.float16))
    Image.fromarray(np.zeros((2, 3), np.uint8)).save(b)
    records = [{"id": "can/test_private/001.png", "category": "can", "split": "test_private", "stem": "001", "native": [3, 2]}]
    monkeypatch.setattr(MODULE, "input_manifest", lambda _root: records)
    tools = tmp_path / "checker with spaces"
    tools.mkdir()
    (tools / "utils.py").write_text("MARKER = 'fixture'\n")
    script = "import pathlib,sys,tarfile\nfrom utils import MARKER\np=pathlib.Path(sys.argv[1])\n"
    if corrupt:
        script += "next(p.rglob('*.tiff')).write_bytes(b'changed after validation')\n"
    script += "with tarfile.open(p.name+'.tar.gz','w:gz') as tar:\n for f in p.rglob('*'):\n  if f.is_file():tar.add(f,arcname=p.name+'/'+f.relative_to(p).as_posix())\n"
    (tools / "check_and_prepare_data_for_upload.py").write_text(script)
    return submission, tools


def test_native_files_survive_checker_pack_and_archive_readback(tmp_path, monkeypatch):
    submission, tools = setup_bundle(tmp_path, monkeypatch)
    result = MODULE.finalize(submission, tmp_path, tools, tmp_path / "output")
    assert result["files"] == 2 and result["archive_members_readback"] and not result["web_submitted"]
    assert (tmp_path / "output/SHA256SUMS.txt").read_text().startswith(result["archive_sha256"])


def test_archive_modified_after_validation_is_rejected(tmp_path, monkeypatch):
    submission, tools = setup_bundle(tmp_path, monkeypatch, corrupt=True)
    with pytest.raises(ValueError, match="checksum differs"):
        MODULE.finalize(submission, tmp_path, tools, tmp_path / "output")
    assert not (tmp_path / "output/validation.json").exists()


def test_existing_archive_and_in_bundle_metadata_are_rejected(tmp_path, monkeypatch):
    submission, tools = setup_bundle(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="outside"):
        MODULE.finalize(submission, tmp_path, tools, submission / "output")
    output = tmp_path / "output"
    output.mkdir()
    prior = output / (submission.name + ".tar.gz")
    prior.write_bytes(b"prior archive")
    with pytest.raises(FileExistsError):
        MODULE.finalize(submission, tmp_path, tools, output)
    assert prior.read_bytes() == b"prior archive"
