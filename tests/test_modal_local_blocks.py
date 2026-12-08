import asyncio
import hashlib

import pytest

pytest.importorskip("modal")
import modal._utils.http_utils as http
from modal_local_blocks import download


def test_local_download_resumes_cached_block_retries_503_and_checks_whole_sha(tmp_path, monkeypatch):
    body = b"abcde\0"
    digest = hashlib.sha256(body).hexdigest()
    cache = tmp_path / ("blocks-" + digest[:24])
    cache.mkdir()
    (cache / "0-3.block").write_bytes(b"abc")
    calls = []

    class Response:
        def __init__(self, status):
            self.status = status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def read(self):
            return b"de"

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def get(self, url):
            calls.append(url)
            assert url == "new"
            return Response(503 if len(calls) == 1 else 200)

    async def no_wait(_):
        pass

    monkeypatch.setattr(http, "_http_client_with_tls", lambda **_: Session())
    monkeypatch.setattr(asyncio, "sleep", no_wait)
    public = {"filename": "outputs.tar", "bytes": 6, "sha256": digest}
    grant = {"blocks": [{"url": "cached", "bytes": 3}, {"url": "new", "bytes": 3}]}
    result = asyncio.run(download(public, grant, tmp_path))
    assert result.read_bytes() == body and calls == ["new", "new"]


def test_short_success_response_is_retried_instead_of_zero_padding_a_lost_block(tmp_path, monkeypatch):
    body = b"x" * 100000
    calls = []

    class Response:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def read(self):
            return b"x" if len(calls) == 1 else body

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        def get(self, url):
            calls.append(url)
            return Response()

    async def no_wait(_):
        pass

    monkeypatch.setattr(http, "_http_client_with_tls", lambda **_: Session())
    monkeypatch.setattr(asyncio, "sleep", no_wait)
    public = {"filename": "outputs.tar", "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    path = asyncio.run(download(public, {"blocks": [{"url": "one", "bytes": len(body)}]}, tmp_path))
    assert path.read_bytes() == body and len(calls) == 2
