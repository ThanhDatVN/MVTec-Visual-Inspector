"""Run strict readback, the unchanged MVTec checker, then hash the final archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

from server_validate_bundle import input_manifest, validate

from inspector.utils.hashing import hash_file


def finalize(submission, data_root, official_tools, output):
    submission, official_tools, output = [Path(p).resolve() for p in (submission, official_tools, output)]
    assert submission.is_dir() and official_tools.is_dir()
    if output.is_relative_to(submission):
        raise ValueError("Keep provenance and archives outside the checked submission directory")
    checker = official_tools / "check_and_prepare_data_for_upload.py"
    utility = official_tools / "utils.py"
    if not checker.is_file() or not utility.is_file():
        raise ValueError("Official MVTec AD2 tools are required")
    records = input_manifest(Path(data_root))
    report = validate(submission, records)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / (submission.name + ".tar.gz")
    if archive.exists():
        raise FileExistsError("Use a fresh output directory; do not overwrite a prior archive")
    bootstrap = "import runpy,sys;sys.path.insert(0,sys.argv[1]);sys.argv=sys.argv[2:];runpy.run_path(sys.argv[0],run_name='__main__')"
    command = [sys.executable, "-c", bootstrap, str(official_tools), str(checker), str(submission)]
    completed = subprocess.run(command, cwd=output, capture_output=True, text=True, check=False)
    (output / "official-checker.log").write_text(completed.stdout + completed.stderr, encoding="utf-8")
    if completed.returncode or not archive.is_file():
        raise RuntimeError("Official checker or packaging failed; see official-checker.log")
    expected = {submission.name + "/" + rel for rel in report["sha256"]}
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != expected or any(not m.isfile() for m in members):
            raise ValueError("Final archive members differ from the validated native outputs")
        for member in members:
            stream = tar.extractfile(member)
            if stream is None:
                raise ValueError("Archive member unreadable")
            hasher = hashlib.sha256()
            with stream:
                for chunk in iter(lambda stream=stream: stream.read(1 << 20), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
            rel = member.name.removeprefix(submission.name + "/")
            if digest != report["sha256"][rel]:
                raise ValueError("Archive readback checksum differs: " + rel)
    report.update(archive=archive.name, archive_bytes=archive.stat().st_size, archive_sha256=hash_file(archive),
                  official_checker_passed=True, archive_members_readback=True,
                  official_sources_sha256={p.name: hash_file(p) for p in (checker, utility)}, web_submitted=False)
    (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "SHA256SUMS.txt").write_text(report["archive_sha256"] + "  " + archive.name + "\n", encoding="utf-8")
    return {k: v for k, v in report.items() if k != "sha256"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--official-tools", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(finalize(args.submission, args.data_root, args.official_tools, args.output)))
