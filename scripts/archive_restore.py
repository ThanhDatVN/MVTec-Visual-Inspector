"""Restore a pinned source revision or checksum-bound assets without starting cloud jobs.

The manifest is owner-controlled operational input, not an executable configuration.
This adapter never modifies historical workers, deletes files or runs training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from urllib.request import urlopen


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(value: str) -> Path:
    """Reject Windows paths as well as POSIX traversal on every platform."""
    pure = PurePosixPath(value)
    if (not value or any(ord(c) < 32 or c in '\\:<>"|?*' for c in value) or pure.is_absolute()
            or any(part in ("", ".", "..") for part in value.split("/"))
            or any(part.rstrip(" .") != part for part in pure.parts)
            or any(re.match(r"(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)", part)
                   for part in pure.parts)):
        raise ValueError("Unsafe relative asset path")
    return Path(*pure.parts)


def validate_manifest(data: dict) -> None:
    if data.get("schema") != 1 or not isinstance(data.get("assets"), list):
        raise ValueError("Unsupported restore manifest")
    seen = set()
    for asset in data["assets"]:
        path = safe_relative(asset["path"]).as_posix().casefold()
        if path.split("/")[0] in ("source", ".hf-readback", "restore-receipt.json"):
            raise ValueError("Asset collides with restore control files")
        if path in seen:
            raise ValueError("Duplicate or case-colliding destination")
        seen.add(path)
        if not re.fullmatch(r"[0-9a-f]{64}", asset["sha256"]) or asset["bytes"] < 0:
            raise ValueError("Invalid digest or byte count")
        source = asset["source"]
        if source["kind"] == "hf":
            if not re.fullmatch(r"[0-9a-f]{40}", source["revision"]):
                raise ValueError("HF restore requires an immutable commit")
            safe_relative(source["filename"])
        elif source["kind"] == "http":
            url = urlsplit(source["url"])
            if url.scheme != "https" or not url.netloc or url.username or url.password or url.query or url.fragment:
                raise ValueError("Use a canonical HTTPS URL without credentials or signed queries")
        elif source["kind"] == "modal":
            safe_relative(source["remote_path"])
        elif source["kind"] != "local":
            raise ValueError("Unsupported read-only source")
        members = asset.get("members", [])
        if members:
            if asset.get("archive_format") not in ("tar", "zip"):
                raise ValueError("Declare a supported dataset archive format")
            validate_manifest({"schema": 1, "assets": [dict(m, source={"kind": "local"}) for m in members]})
            archive_names = [m["archive_path"] for m in members]
            if len(archive_names) != len(set(archive_names)):
                raise ValueError("Duplicate archive member binding")
            for name in archive_names:
                safe_relative(name)
            for member in members:
                key = member["path"].casefold()
                if key in seen:
                    raise ValueError("Colliding extracted destination")
                seen.add(key)


def selected_assets(data: dict, mode: str, experiment: str | None) -> list[dict]:
    if mode == "experiment":
        if not experiment or experiment not in data.get("experiments", {}):
            raise ValueError("Select a recorded experiment ID")
        ids = data["experiments"][experiment]["asset_paths"]
        result = [a for a in data["assets"] if a["path"] in ids]
        if set(ids) != {a["path"] for a in result}:
            raise ValueError("Experiment references unavailable assets")
        return result
    return [a for a in data["assets"] if mode == "all" or mode in a["groups"]]


def checked_file(path: Path, asset: dict) -> None:
    if path.stat().st_size != asset["bytes"] or sha256(path) != asset["sha256"]:
        raise ValueError("Asset byte count or SHA-256 mismatch; preserve failed copy for inspection")


@contextmanager
def quiet_transport():
    """Native SDK diagnostics can embed signed URLs; emit only our safe receipt."""
    saved = os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(null)


def reject_linked_parents(path: Path) -> None:
    for parent in (path, *path.parents):
        if parent.is_symlink() or (parent.exists() and getattr(parent.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("Symlinks and filesystem reparse points are forbidden in the destination")


def restore_asset(asset: dict, destination: Path) -> dict:
    target = destination / safe_relative(asset["path"])
    # The destination is new. Also reject links introduced concurrently into its parents.
    reject_linked_parents(target.parent)
    target.parent.mkdir(parents=True, exist_ok=True)
    source = asset["source"]
    kind = source["kind"]
    if kind == "local":
        original = Path(source["local_path"])
        checked_file(original, asset)
        with original.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out, 4 << 20)
    elif kind == "http":
        with urlopen(source["url"], timeout=60) as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out, 4 << 20)
    elif kind == "hf":
        # Keep staging for audit; no deletion is performed, including on failure.
        with quiet_transport():
            from huggingface_hub import hf_hub_download

            original = Path(hf_hub_download(
                source["repo_id"], source["filename"], repo_type=source.get("repo_type", "dataset"),
                revision=source["revision"], cache_dir=destination / ".hf-readback"))
        checked_file(original, asset)
        with original.open("rb") as inp, target.open("xb") as out:
            shutil.copyfileobj(inp, out, 4 << 20)
    else:
        with quiet_transport():
            import modal

            volume = modal.Volume.from_name(source["volume"], create_if_missing=False)
            with target.open("xb") as out:
                for block in volume.read_file(source["remote_path"]):
                    out.write(block)
    checked_file(target, asset)
    result = {"path": asset["path"], "bytes": asset["bytes"], "sha256": asset["sha256"],
              "status": "RESTORED_FULL_SHA_VERIFIED", "source_kind": kind}
    if asset.get("members"):
        result["extracted_members"] = restore_members(target, asset, destination)
    return result


def restore_members(path: Path, asset: dict, destination: Path) -> int:
    wanted = {m["archive_path"]: m for m in asset["members"]}
    seen = set()

    def copy(name, stream):
        relative = name.removeprefix("./")
        safe_relative(relative)
        if relative in seen:
            raise ValueError("Duplicate archive file")
        seen.add(relative)
        if relative not in wanted:
            return
        binding = wanted[relative]
        target = destination / safe_relative(binding["path"])
        reject_linked_parents(target.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as output:
            shutil.copyfileobj(stream, output, 1 << 20)
        checked_file(target, binding)

    if asset["archive_format"] == "zip":
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError("Archive links are forbidden")
                if member.is_dir():
                    safe_relative(member.filename.rstrip("/"))
                    continue
                with archive.open(member) as stream:
                    copy(member.filename, stream)
    else:
        with tarfile.open(path, mode="r|*") as archive:
            for member in archive:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError("Archive special files and links are forbidden")
                with archive.extractfile(member) as stream:
                    copy(member.name, stream)
    if set(wanted) - seen:
        raise ValueError("Dataset archive is missing pinned members")
    return len(wanted)


def restore_source(destination: Path, revision: str, bundle: Path | None,
                   bundle_sha: str | None) -> Path:
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Source restore requires a complete Git commit SHA")
    if bundle and (not bundle_sha or sha256(bundle) != bundle_sha):
        raise ValueError("Source bundle digest mismatch or missing")
    source = destination / "source"
    repository = str(bundle) if bundle else "https://github.com/ThanhDatVN/MVTec-Visual-Inspector.git"
    commands = [["git", "clone", "--no-checkout", repository, str(source)],
                ["git", "-C", str(source), "checkout", "--detach", revision],
                ["git", "-C", str(source), "fsck", "--full"]]
    for number, command in enumerate(commands):
        result = subprocess.run(command, capture_output=True)
        # Git output from the fixed public URL/local bundle does not contain auth values.
        (destination / f"source-step-{number}.log").write_bytes(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError("Pinned source restore failed; inspect source step log")
    actual = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"]).decode().strip()
    if actual != revision:
        raise ValueError("Restored source revision differs")
    return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True,
                        choices=("source", "environment", "model", "dataset", "all", "experiment"))
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--source-bundle", type=Path)
    parser.add_argument("--bundle-sha256")
    parser.add_argument("--experiment-id")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    source_mode = args.mode in ("source", "environment", "all", "experiment")
    data = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else {"schema": 1, "assets": []}
    validate_manifest(data)
    if args.mode in ("model", "dataset", "all", "experiment") and not args.manifest:
        raise ValueError("This mode requires an explicit checksum manifest")
    assets = selected_assets(data, args.mode, args.experiment_id)
    revision = args.revision or data.get("source_commit")
    if args.mode == "experiment":
        revision = data["experiments"][args.experiment_id].get("source_commit", revision)
    if source_mode and (not revision or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise ValueError("Pin the complete source SHA")
    if args.mode in ("model", "dataset", "experiment") and not assets:
        raise ValueError("No assets selected; this is not a successful restore")
    unresolved = args.destination.expanduser().absolute()
    reject_linked_parents(unresolved)
    destination = unresolved.resolve()
    if destination.exists():
        raise ValueError("Choose a new destination; existing directories are preserved")
    summary = {"mode": args.mode, "plan_only": args.plan_only, "source_commit": revision,
               "asset_count": len(assets), "asset_bytes": sum(a["bytes"] for a in assets),
               "cloud_compute_calls": 0, "deleted_files": 0,
               "inference_or_training_run": False}
    if args.plan_only:
        print(json.dumps(summary))
        return 0
    destination.mkdir(parents=True)
    if source_mode:
        source = restore_source(destination, revision, args.source_bundle, args.bundle_sha256)
        if args.mode in ("environment", "all"):
            command = [sys.executable, "-m", "pip", "install", "--target", str(destination / "dependencies"),
                       str(source) + "[dev,benchmark]", "modal==1.7.0", "python-dotenv", "huggingface-hub>=1.0", "--disable-pip-version-check"]
            with (destination / "dependency-install.log").open("wb") as log:
                if subprocess.run(command, stdout=log, stderr=log).returncode:
                    raise RuntimeError("CPU dependency restore failed; inspect install log")
            summary["environment"] = "CPU_DEPENDENCIES_INSTALLED_TESTS_REQUIRE_SEPARATE_RUN"
            if args.mode == "all":
                # A fresh interpreter may have no service SDK until this install.
                sys.path.insert(0, str(destination / "dependencies"))
    summary["assets"] = [restore_asset(asset, destination) for asset in assets]
    summary["passed"] = True
    (destination / "restore-receipt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "assets"}))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        # Remote exceptions can contain signed URLs. Do not echo their messages.
        print(json.dumps({"passed": False, "error_type": type(error).__name__, "raw_error_suppressed": True}))
        raise SystemExit(2) from None
