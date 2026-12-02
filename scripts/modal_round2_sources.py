"""Download the three pinned public source archives into ignored research artifacts."""

from __future__ import annotations

import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

PINS = {
    'superadd': {'repository': 'LukasRoom/SuperADD', 'commit': '44cf25144442fbbc1334ea59d1632327a4376d1a',
                 'archive_sha256': '0cac005b973494f44d8c6523f8a4b4151738c947618106c60dbc56f9c3a3d0c4'},
    'isvl': {'repository': 'ISVL119/isvl-plusplus', 'commit': 'ba197c84a09b7acba4a47f0a6f5a424d6a05a6eb',
             'archive_sha256': '73fefa45b95fccc0d98e1cffc96835366c5bbf724c10221ad80bfa05c80496fe'},
    'dinov3': {'repository': 'facebookresearch/dinov3', 'commit': '6876159a11b4df116f30f667f8c9888617df0751',
               'archive_sha256': '94da41da596633a73619078bb3bbde64ff3be95c55e8658638fa57c542cc4fe7'},
}


def main():
    root = Path(__file__).resolve().parents[1] / 'artifacts/research/round2'
    root.mkdir(parents=True, exist_ok=True)
    for name, pin in PINS.items():
        archive = root / f'{name}.tar.gz'
        if not archive.exists():
            url = f"https://codeload.github.com/{pin['repository']}/tar.gz/{pin['commit']}"
            with urllib.request.urlopen(url, timeout=60) as source, archive.open('wb') as target:
                while block := source.read(8 << 20):
                    target.write(block)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != pin['archive_sha256']:
            raise ValueError(f'{name}: upstream archive SHA mismatch')
        destination = root / name
        destination.mkdir(exist_ok=True)
        with tarfile.open(archive) as tar:
            for entry in tar:
                parts = PurePosixPath(entry.name).parts
                if len(parts) <= 1:
                    continue
                if '..' in parts or entry.issym() or entry.islnk():
                    raise ValueError('unsafe source archive member')
                entry.name = PurePosixPath(*parts[1:]).as_posix()
                tar.extract(entry, destination, filter='data')
    (root / 'source-receipts.json').write_text(json.dumps(PINS, indent=2), encoding='utf-8')
    print('Verified three pinned public source archives; licenses retained in ignored artifacts')


if __name__ == '__main__':
    main()
