"""Restore safety and real file/archive roundtrips; no remote or paid services."""
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import zipfile
from types import SimpleNamespace

import pytest
from archive_restore import restore_asset, safe_relative, selected_assets, validate_manifest


def binding(path, content, source):
    return {"path": path, "bytes": len(content), "sha256": hashlib.sha256(content).hexdigest(),
            "groups": ["model"], "source": source}


@pytest.mark.parametrize("path", ["../escape", "C:/escape", "a\\escape", "a/../escape", "CON.txt", "a/file.", "a//file", "a:name", "a?b"])
def test_rejects_cross_platform_escape_and_alias(path):
    with pytest.raises(ValueError):
        safe_relative(path)


def test_rejects_mutable_hf_and_signed_credentials():
    for source in ({"kind": "hf", "revision": "main", "filename": "model.npz"},
                   {"kind": "http", "url": "https://example.org/file?token=secret"}):
        with pytest.raises(ValueError):
            validate_manifest({"schema": 1, "assets": [binding("model.npz", b"x", source)]})


def test_rejects_case_aliases_and_control_collisions():
    for paths in (("Model.npz", "model.npz"), ("source/file",)):
        assets = [binding(path, b"x", {"kind": "local"}) for path in paths]
        with pytest.raises(ValueError):
            validate_manifest({"schema": 1, "assets": assets})


def test_local_restore_is_byte_exact_and_never_overwrites(tmp_path):
    original = tmp_path / "original.bin"
    original.write_bytes(b"frozen-state\x00\xff")
    item = binding("model/state.bin", original.read_bytes(), {"kind": "local", "local_path": str(original)})
    destination = tmp_path / "restored"
    validate_manifest({"schema": 1, "assets": [item]})
    assert restore_asset(item, destination)["status"] == "RESTORED_FULL_SHA_VERIFIED"
    assert (destination / item["path"]).read_bytes() == original.read_bytes()
    with pytest.raises(FileExistsError):
        restore_asset(item, destination)
    original.write_bytes(b"corrupted-state")
    with pytest.raises(ValueError):
        restore_asset(item, tmp_path / "second")
    assert not (tmp_path / "second" / item["path"]).exists()


@pytest.mark.parametrize("kind", ["zip", "tar"])
def test_pinned_dataset_members_roundtrip(tmp_path, kind):
    path = tmp_path / ("data." + kind)
    content = b"synthetic-fixture-only"
    if kind == "zip":
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("dataset/sample.bin", content)
    else:
        with tarfile.open(path, "w") as archive:
            info = tarfile.TarInfo("dataset/sample.bin")
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    item = binding("downloads/data." + kind, path.read_bytes(), {"kind": "local", "local_path": str(path)})
    member = binding("data/sample.bin", content, {"kind": "local"})
    member.pop("source")
    member["archive_path"] = "dataset/sample.bin"
    item.update(archive_format=kind, members=[member])
    validate_manifest({"schema": 1, "assets": [item]})
    assert restore_asset(item, tmp_path / "restored")["extracted_members"] == 1
    assert (tmp_path / "restored/data/sample.bin").read_bytes() == content


def test_archive_traversal_is_not_written(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("../escape.txt", b"escape")
    item = binding("downloads/bad.zip", path.read_bytes(), {"kind": "local", "local_path": str(path)})
    member = binding("data/expected.bin", b"expected", {"kind": "local"})
    member.pop("source")
    member["archive_path"] = "expected.bin"
    item.update(archive_format="zip", members=[member])
    with pytest.raises(ValueError):
        restore_asset(item, tmp_path / "restored")
    assert not (tmp_path / "escape.txt").exists()


def test_experiment_requires_every_recorded_asset():
    data = {"assets": [], "experiments": {"r1": {"asset_paths": ["missing.npz"]}}}
    with pytest.raises(ValueError):
        selected_assets(data, "experiment", "r1")


def test_modal_restore_only_reads_an_existing_volume(tmp_path, monkeypatch):
    calls = []

    def from_name(name, *, create_if_missing):
        calls.append((name, create_if_missing))
        return SimpleNamespace(read_file=lambda path: iter([b"ab", b"c"]))

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(Volume=SimpleNamespace(from_name=from_name)))
    item = binding("model/state.bin", b"abc", {"kind": "modal", "volume": "existing", "remote_path": "state.bin"})
    restore_asset(item, tmp_path / "restored")
    assert calls == [("existing", False)]
    assert (tmp_path / "restored/model/state.bin").read_bytes() == b"abc"


def test_remote_native_stderr_is_suppressed_and_files_preserved(tmp_path, monkeypatch, capfd):
    def failed_download(*args, **kwargs):
        os.write(2, b"synthetic signed transport diagnostic must stay hidden\n")
        raise RuntimeError("synthetic remote failure")

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=failed_download))
    item = binding("model/state.bin", b"abc", {"kind": "hf", "repo_id": "owner/repo", "filename": "state.bin", "revision": "a" * 40})
    with pytest.raises(RuntimeError):
        restore_asset(item, tmp_path / "restored")
    assert "transport diagnostic" not in capfd.readouterr().err
    assert (tmp_path / "restored/model").is_dir()


def test_all_restores_hf_asset_with_only_newly_installed_sdk(tmp_path):
    """A clean interpreter must use the SDK installed by All, without a global SDK."""
    import archive_restore

    payload = tmp_path / "payload.bin"
    payload.write_bytes(b"fresh-environment-state")
    marker = tmp_path / "sdk-used.txt"
    destination = tmp_path / "restored"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema": 1, "source_commit": "a" * 40, "assets": [
        binding("model/state.bin", payload.read_bytes(), {
            "kind": "hf", "repo_id": "fixture/private", "filename": "state.bin", "revision": "b" * 40,
        }),
    ]}), encoding="utf-8")
    sdk = ("from pathlib import Path\n"
           "def hf_hub_download(*args, **kwargs):\n"
           f"    Path({str(marker)!r}).write_text('used', encoding='ascii')\n"
           f"    return {str(payload)!r}\n")
    runner = tmp_path / "clean_runner.py"
    runner.write_text(f'''
import sys, sysconfig, importlib.util
from pathlib import Path
from types import SimpleNamespace
stdlib = Path(sysconfig.get_path('stdlib'))
sys.path[:] = [str(stdlib), str(stdlib / 'lib-dynload'),
               str(Path(sys.base_prefix) / 'DLLs'), str(Path(sys.executable).parent),
               *[p for p in sys.path if p.endswith('.zip')]]
spec = importlib.util.spec_from_file_location('restore_adapter', {archive_restore.__file__!r})
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
def source(destination, revision, bundle, bundle_sha):
    path = destination / 'source'
    path.mkdir()
    return path
def install(command, **kwargs):
    target = Path(command[command.index('--target') + 1])
    target.mkdir()
    (target / 'huggingface_hub.py').write_text({sdk!r}, encoding='utf-8')
    return SimpleNamespace(returncode=0)
adapter.restore_source = source
adapter.subprocess.run = install
sys.argv = ['archive_restore', '--mode', 'all', '--manifest', {str(manifest)!r},
            '--destination', {str(destination)!r}]
raise SystemExit(adapter.main())
''', encoding="utf-8")
    result = subprocess.run([sys.executable, "-I", "-S", str(runner)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker.read_text(encoding="ascii") == "used"
    assert (destination / "model/state.bin").read_bytes() == payload.read_bytes()
