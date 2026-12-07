"""Extract registered private RGB bytes only; never infer labels or read ground truth."""
from __future__ import annotations

import hashlib
import tarfile
from pathlib import Path, PurePosixPath


def extract_registered(stream, root, records):
    root = Path(root).resolve()
    wanted = {}
    for row in records:
        rel = PurePosixPath(row["id"])
        if (rel.is_absolute() or ".." in rel.parts or "\\" in row["id"] or len(rel.parts) != 3
                or rel.parts[1] not in ("test_private", "test_private_mixed") or rel.suffix != ".png"
                or row["id"] in wanted):
            raise ValueError("invalid unique registered private RGB path")
        wanted[row["id"]] = row
    if not wanted:
        raise ValueError("empty private RGB registration")
    remaining = set(wanted)
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            if member.name not in remaining:
                continue
            row = wanted[member.name]
            if not member.isfile() or member.size != row["bytes"]:
                raise ValueError("private RGB archive member type/size mismatch")
            destination = root / member.name
            if not destination.resolve().is_relative_to(root) or destination.is_symlink():
                raise ValueError("private RGB path escapes data root")
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".png.part")
            digest = hashlib.sha256()
            with archive.extractfile(member) as source, temporary.open("wb") as target:
                while block := source.read(4 << 20):
                    digest.update(block)
                    target.write(block)
            if digest.hexdigest() != row["input_sha256"]:
                temporary.unlink()
                raise ValueError("private RGB checksum mismatch")
            temporary.replace(destination)
            remaining.remove(member.name)
            if not remaining:
                break
    if remaining:
        raise ValueError("archive misses registered private RGB files")
    return len(wanted)
