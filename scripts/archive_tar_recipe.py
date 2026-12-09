"""Preserve exact historical TAR bytes without duplicating canonical dataset pixels.

Only uncompressed TARs whose regular members match canonical data/raw files are
supported. Recipes retain header/padding bytes, paths and hashes, never member pixels.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive_restore import safe_relative
from audit_project_security import PATTERNS


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_path(root: Path, relative: str) -> Path:
    if not relative.startswith("data/raw/"):
        raise ValueError("Canonical inputs must be under data/raw")
    path = root / safe_relative(relative)
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("Canonical source escapes the workspace")
    return path


def auxiliary_path(root: Path, relative: str) -> Path:
    if not relative.startswith(("reports/", "configs/")) or not relative.endswith(".json"):
        raise ValueError("Explicit auxiliary JSON must be under reports/ or configs/")
    path = root / safe_relative(relative)
    if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError("Auxiliary metadata escapes the workspace")
    raw = path.read_bytes()
    if len(raw) > 256 << 10 or any(re.search(pattern, raw) for pattern in PATTERNS.values()):
        raise ValueError("Oversized or sensitive auxiliary metadata")
    data = json.loads(raw)

    def inspect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.lower() in ("password", "secret", "api_key", "hf_token", "github_token", "modal_token_secret", "pixels", "image_data", "base64"):
                    raise ValueError("Auxiliary JSON contains a credential/pixel field")
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)
        elif isinstance(value, str) and (len(value) > 4096 or "data:image" in value or "image/png;base64" in value):
            raise ValueError("Auxiliary JSON contains an encoded or oversized value")
    inspect(data)
    return path


def record(archive: Path, canonical_manifest: Path, root: Path, metadata_sources=()) -> dict:
    by_hash = {}
    with canonical_manifest.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["original_path"].startswith("data/raw/") and row["sha256"]:
                by_hash.setdefault(row["sha256"], dict(row, kind="canonical_file"))
    for source in metadata_sources:
        relative = source.resolve().relative_to(root.resolve()).as_posix()
        path = auxiliary_path(root, relative)
        by_hash[digest(path)] = {"original_path": relative, "bytes": path.stat().st_size,
                               "kind": "auxiliary_json"}
    files = []
    last_member_end = 0
    with tarfile.open(archive, mode="r:") as tar:
        for member in tar:
            name = member.name.removeprefix("./").rstrip("/")
            if name:
                safe_relative(name)
            if not (member.isfile() or member.isdir()) or member.sparse:
                raise ValueError("TAR links, sparse and special members are unsupported")
            if member.isdir() and member.size:
                raise ValueError("Directory payload is unsupported")
            last_member_end = max(last_member_end, member.offset_data + ((member.size + 511) // 512) * 512)
            if not member.isfile():
                continue
            h = hashlib.sha256()
            with tar.extractfile(member) as stream:
                for chunk in iter(lambda: stream.read(4 << 20), b""):
                    h.update(chunk)
            sha = h.hexdigest()
            if sha not in by_hash or int(by_hash[sha]["bytes"]) != member.size:
                raise ValueError("A TAR member is not an exact canonical raw-data file")
            row = by_hash[sha]
            (canonical_path if row["kind"] == "canonical_file" else auxiliary_path)(root, row["original_path"])
            files.append({"kind": row["kind"], "path": row["original_path"], "member": member.name,
                          "sha256": sha, "bytes": member.size, "offset": member.offset_data})
    if not files:
        raise ValueError("Empty or unsupported dataset TAR")
    segments = []
    position = 0
    with archive.open("rb") as stream:
        for file in files:
            gap_size = file["offset"] - position
            if not 0 <= gap_size <= 16 << 20:
                raise ValueError("Unexpected TAR header span")
            stream.seek(position)
            gap = stream.read(gap_size)
            segments.append({"kind": "tar_metadata", "bytes": len(gap),
                             "base64": base64.b64encode(gap).decode("ascii")})
            segments.append({k: v for k, v in file.items() if k != "offset"})
            position = file["offset"] + file["bytes"]
        if archive.stat().st_size - position > 16 << 20:
            raise ValueError("Unexpected TAR trailer span")
        stream.seek(position)
        tail = stream.read()
        if any(tail[max(0, last_member_end - position):]):
            raise ValueError("Nonzero payload after the final TAR member")
        segments.append({"kind": "tar_metadata", "bytes": len(tail),
                         "base64": base64.b64encode(tail).decode("ascii")})
    return {"schema": 1, "format": "EXACT_UNCOMPRESSED_TAR_RECIPE_NO_MEMBER_PIXELS",
            "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive),
            "canonical_file_count": sum(f["kind"] == "canonical_file" for f in files),
            "auxiliary_json_count": sum(f["kind"] == "auxiliary_json" for f in files),
            "metadata_bytes": sum(s["bytes"] for s in segments if s["kind"] == "tar_metadata"),
            "license_notice": "Project adapter source MIT; MVTec dataset conditions/attribution remain separate. No dataset pixel bytes are embedded.",
            "segments": segments}


def rebuild(recipe: dict, root: Path, output: Path | None = None) -> dict:
    if recipe.get("schema") != 1 or recipe.get("format") != "EXACT_UNCOMPRESSED_TAR_RECIPE_NO_MEMBER_PIXELS":
        raise ValueError("Unsupported recipe")
    if output and output.exists():
        raise ValueError("Existing outputs are preserved")
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
    handle = output.open("xb") if output else None
    h = hashlib.sha256()
    count = 0

    def consume(chunk):
        nonlocal count
        h.update(chunk)
        count += len(chunk)
        if handle:
            handle.write(chunk)

    try:
        for item in recipe["segments"]:
            if item["kind"] == "tar_metadata":
                raw = base64.b64decode(item["base64"], validate=True)
                if len(raw) != item["bytes"] or len(raw) > 16 << 20:
                    raise ValueError("Invalid TAR metadata span")
                consume(raw)
            elif item["kind"] in ("canonical_file", "auxiliary_json"):
                path = (canonical_path if item["kind"] == "canonical_file" else auxiliary_path)(root, item["path"])
                source_hash = hashlib.sha256()
                n = 0
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(4 << 20), b""):
                        source_hash.update(chunk)
                        n += len(chunk)
                        consume(chunk)
                if n != item["bytes"] or source_hash.hexdigest() != item["sha256"]:
                    raise ValueError("Canonical input bytes changed; output retained for inspection")
            else:
                raise ValueError("Unsupported recipe segment")
        if count != recipe["archive_bytes"] or h.hexdigest() != recipe["archive_sha256"]:
            raise ValueError("Reconstructed TAR differs from the frozen artifact")
    finally:
        if handle:
            handle.close()
    return {"passed": True, "archive_bytes": count, "archive_sha256": h.hexdigest(),
            "output_written": output is not None, "dataset_member_pixels_in_recipe": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("record", "verify", "restore"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--canonical-manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-source", type=Path, action="append", default=[])
    args = parser.parse_args()
    if args.mode == "record":
        if not args.archive or not args.canonical_manifest or args.recipe.exists():
            raise ValueError("Record requires an archive, canonical manifest and new recipe path")
        data = record(args.archive, args.canonical_manifest, args.root, args.metadata_source)
        result = rebuild(data, args.root)
        args.recipe.parent.mkdir(parents=True, exist_ok=True)
        with args.recipe.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(data, separators=(",", ":")) + "\n")
        result.update(recipe_bytes=args.recipe.stat().st_size, canonical_file_count=data["canonical_file_count"])
    else:
        if args.mode == "restore" and not args.output:
            raise ValueError("Restore requires a new output path")
        result = rebuild(json.loads(args.recipe.read_text(encoding="utf-8")), args.root,
                         args.output if args.mode == "restore" else None)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
