"""Resumable local scoped block downloads; retries preserve successful chunks and bounded memory."""
from __future__ import annotations

import asyncio
from pathlib import Path

from inspector.utils.hashing import hash_file


async def download(public, grant, destination):
    from modal._utils.http_utils import _http_client_with_tls

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / public["filename"]
    assert Path(public["filename"]).name == public["filename"]
    if target.exists() and hash_file(target) == public["sha256"]:
        return target
    cache = destination / ("blocks-" + public["sha256"][:24])
    cache.mkdir(exist_ok=True)
    transferred, requested = 0, 0
    async with _http_client_with_tls(timeout=120) as session:
        async def fetch(index, block):
            nonlocal transferred, requested
            path = cache / (str(index) + "-" + str(block["bytes"]) + ".block")
            if path.is_file() and path.stat().st_size == block["bytes"]:
                return path
            for attempt in range(4):
                if requested + block["bytes"] > 3 * public["bytes"]:
                    raise RuntimeError("Registered archive retry/egress envelope exhausted")
                requested += block["bytes"]
                try:
                    async with session.get(block["url"]) as response:
                        if response.status != 200:
                            raise RuntimeError("HTTP " + str(response.status))
                        body = await response.read()
                    transferred += len(body)
                    assert len(body) <= block["bytes"]
                    # Output tar/npz archives have at most small zero padding.
                    # A successful but much shorter interior response can be
                    # an incomplete volume read, not a legitimate zero tail.
                    if block["bytes"] - len(body) > 65536:
                        raise RuntimeError("Suspiciously truncated successful block response")
                    padded = body.ljust(block["bytes"], b"\0")
                    import hashlib
                    expected_sha = hashlib.sha256(padded).hexdigest()
                    temporary = path.with_suffix(".partial")
                    temporary.write_bytes(padded)
                    assert hash_file(temporary) == expected_sha
                    temporary.replace(path)
                    return path
                except Exception as exc:
                    if attempt == 3:
                        raise RuntimeError("Local scoped block retry exhausted: " + type(exc).__name__) from None
                    await asyncio.sleep(2 ** attempt)
        for start in range(0, len(grant["blocks"]), 8):
            await asyncio.gather(*(fetch(i, grant["blocks"][i]) for i in range(start, min(start + 8, len(grant["blocks"])))))
            if start % 128 == 0:
                print(f"Scoped download: {min(start + 8, len(grant['blocks']))}/{len(grant['blocks'])} cached blocks", flush=True)
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as stream:
        for i, block in enumerate(grant["blocks"]):
            with (cache / (str(i) + "-" + str(block["bytes"]) + ".block")).open("rb") as part:
                while body := part.read(4 << 20):
                    stream.write(body)
    assert temporary.stat().st_size == public["bytes"] and hash_file(temporary) == public["sha256"]
    temporary.replace(target)
    print(f"Whole archive SHA verified; newly transferred {transferred} bytes", flush=True)
    return target
