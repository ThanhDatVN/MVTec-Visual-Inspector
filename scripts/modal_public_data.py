"""Stream only manifest-listed public files from an official AD 2 archive."""

from __future__ import annotations

import hashlib
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from inspector.utils.hashing import hash_file


class RangeReader:
    """Bounded parallel HTTP reads presented as an ordered gzip byte stream."""

    def __init__(self, url: str, *, parallel: int = 8, chunk_bytes: int = 8 << 20, opener=None):
        self.url, self.parallel, self.chunk_bytes = url, parallel, chunk_bytes
        self.opener = opener or urllib.request.urlopen
        with self.opener(self.request(0, 0), timeout=90) as response:
            if response.status != 206:
                raise ValueError('official archive server does not support range downloads')
            self.total = int(response.headers['Content-Range'].rsplit('/', 1)[1])
            response.read()
        self.pool = ThreadPoolExecutor(max_workers=parallel)
        self.pending = {}
        self.next_chunk, self.offset, self.current = 0, 0, b''
        self.count = (self.total + chunk_bytes - 1) // chunk_bytes
        for i in range(min(parallel, self.count)):
            self.pending[i] = self.pool.submit(self.fetch, i)

    def request(self, start, end):
        return urllib.request.Request(self.url, headers={
            'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={start}-{end}'})

    def fetch(self, index):
        start = index * self.chunk_bytes
        end = min(self.total, start + self.chunk_bytes) - 1
        with self.opener(self.request(start, end), timeout=90) as response:
            if response.status != 206 or response.headers['Content-Range'] != f'bytes {start}-{end}/{self.total}':
                raise ValueError('archive range response does not match the request')
            result = response.read()
        if len(result) != end - start + 1:
            raise ValueError('truncated archive range')
        return result

    def read(self, size):
        if size < 0:
            raise ValueError('archive reads must be bounded')
        pieces = []
        while size:
            if self.offset == len(self.current):
                if self.next_chunk == self.count:
                    break
                index = self.next_chunk
                self.current = self.pending.pop(index).result()
                self.offset = 0
                self.next_chunk += 1
                later = index + self.parallel
                if later < self.count:
                    self.pending[later] = self.pool.submit(self.fetch, later)
            take = min(size, len(self.current) - self.offset)
            pieces.append(self.current[self.offset:self.offset + take])
            self.offset += take
            size -= take
        return b''.join(pieces)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown(wait=True, cancel_futures=True)


def public_files(manifest: dict) -> dict[str, str]:
    wanted = {}
    for entry in manifest['entries']:
        split = entry['split']
        if split not in ('train', 'validation', 'test_public'):
            raise ValueError('non-public split in manifest')
        for key, digest in (('id', 'sha256'), ('mask', 'mask_sha256')):
            if not entry[key]:
                continue
            path = PurePosixPath(entry[key])
            if (path.is_absolute() or '..' in path.parts
                    or path.parts[:2] != (manifest['category'], split)):
                raise ValueError('file outside public category split')
            wanted[path.as_posix()] = entry[digest]
    return wanted


def extract_public(stream, root: Path, wanted: dict[str, str], progress=None) -> int:
    """Verify before atomic rename; private members are never written to disk."""
    remaining = {rel: digest for rel, digest in wanted.items()
                 if not (root / rel).is_file() or hash_file(root / rel) != digest}
    if not remaining:
        return 0
    count = 0
    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
        for member in archive:
            name = PurePosixPath(member.name).as_posix()
            if name not in remaining:
                continue
            if not member.isfile():
                raise ValueError('expected public file is not a regular archive member')
            destination = root / name
            if not destination.resolve().is_relative_to(root.resolve()):
                raise ValueError('public file escapes data root')
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.part')
            digest = hashlib.sha256()
            with archive.extractfile(member) as source, temporary.open('wb') as target:
                while block := source.read(4 << 20):
                    digest.update(block)
                    target.write(block)
            if digest.hexdigest() != remaining[name]:
                raise ValueError('public file checksum mismatch')
            temporary.replace(destination)
            del remaining[name]
            count += 1
            if progress and (count % 50 == 0 or not remaining):
                progress(count)
            if not remaining:
                break
    if remaining:
        raise ValueError(f'archive missing {len(remaining)} required public files')
    return count
