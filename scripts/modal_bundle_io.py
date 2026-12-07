"""Owner-scoped transfer and exact indexed-bundle extraction with bounded memory."""
from __future__ import annotations

import asyncio
import json
import tarfile
from pathlib import Path, PurePosixPath

from inspector.utils.hashing import hash_file


def safe_relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts or path.as_posix() != name:
        raise ValueError("Noncanonical bundle path")
    return path


def unpack_indexed(archive, destination, index_sha256):
    """Reject unindexed, duplicated, symbolic and mutated members before extraction."""
    with tarfile.open(archive) as tar:
        members = tar.getmembers()
        names = [m.name for m in members]
        if len(names) != len(set(names)) or not all(m.isfile() for m in members):
            raise ValueError("Bundle contains duplicate or nonregular members")
        by_name = {m.name: m for m in members}
        for name in names:
            safe_relative(name)

        def json_member(name, digest):
            import hashlib
            member = by_name[name]
            if member.size > 512 * 1024:
                raise ValueError("Bundle index exceeds registered shard bound")
            body = tar.extractfile(member).read()
            if hashlib.sha256(body).hexdigest() != digest:
                raise ValueError("Bundle index SHA mismatch")
            return json.loads(body)

        root = json_member("index.json", index_sha256)
        expected = {"index.json": {"sha256": index_sha256, "bytes": by_name["index.json"].size}}

        def include(row):
            safe_relative(row["path"])
            if row["path"] in expected:
                raise ValueError("Repeated indexed path")
            expected[row["path"]] = row

        for row in root["global_files"]:
            include(row)
        for cat, row in root["categories"].items():
            if row["path"] != cat + "/index.json":
                raise ValueError("Category index path differs")
            include(row)
            index = json_member(row["path"], row["sha256"])
            if index["category"] != cat:
                raise ValueError("Category identity differs")
            for item in index["files"]:
                if not item["path"].startswith(cat + "/"):
                    raise ValueError("Category file outside shard")
                include(item)
        if set(expected) != set(names):
            raise ValueError("Bundle members differ from exact file index")
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        for name, row in expected.items():
            member = by_name[name]
            if member.size != row["bytes"]:
                raise ValueError("Bundle member length mismatch")
            target = destination / name
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Bundle target escapes root")
            if target.exists() and (not target.is_file() or target.is_symlink()):
                raise ValueError("Bundle target is not a regular file")
            if target.exists() and hash_file(target) == row["sha256"]:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".partial")
            with tar.extractfile(member) as source, temporary.open("wb") as stream:
                while block := source.read(4 << 20):
                    stream.write(block)
            if hash_file(temporary) != row["sha256"]:
                raise ValueError("Bundle member SHA mismatch")
            temporary.replace(target)
    return root


async def download_scoped(files, grants, destination):
    """Stream up to eight SDK blocks concurrently; pad v2 zero tails exactly."""
    from modal._utils.http_utils import _http_client_with_tls

    assert len(files) == len(grants["files"])
    async with _http_client_with_tls(timeout=120) as session:
        for public, grant in zip(files, grants["files"]):
            assert all(public[k] == grant[k] for k in ("filename", "sha256", "bytes"))
            name = public["filename"]
            assert safe_relative(name).name == name
            path = Path(destination) / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.is_file() and hash_file(path) == public["sha256"]:
                continue
            temporary = path.with_name(path.name + ".partial")

            async def fetch(block):
                try:
                    async with session.get(block["url"]) as response:
                        if response.status != 200:
                            raise RuntimeError("Scoped block HTTP " + str(response.status))
                        body = await response.read()
                except Exception as exc:
                    detail = str(exc) if isinstance(exc, RuntimeError) else type(exc).__name__
                    raise RuntimeError("Scoped transfer failed: " + detail) from None
                assert len(body) <= block["bytes"]
                return body.ljust(block["bytes"], b"\0")

            with temporary.open("wb") as stream:
                for start in range(0, len(grant["blocks"]), 8):
                    blocks = await asyncio.gather(*(fetch(b) for b in grant["blocks"][start:start + 8]))
                    for block in blocks:
                        stream.write(block)
                    del blocks
            assert temporary.stat().st_size == public["bytes"] and hash_file(temporary) == public["sha256"]
            temporary.replace(path)
            print(name + ": complete SHA verified", flush=True)
