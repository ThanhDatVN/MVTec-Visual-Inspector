"""Scan every Git-history blob and tracked notebook without printing matches."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    "hf_token": rb"\bhf_[A-Za-z0-9]{25,}\b",
    "github_token": rb"\bgh[pousr]_[A-Za-z0-9]{30,}\b",
    "github_fine_grained": rb"\bgithub_pat_[A-Za-z0-9_]{35,}\b",
    "modal_key": rb"\b(?<!-)(?:ak|as)-[A-Za-z0-9_-]{20,}\b",
    "signed_download": rb"(?:X-Amz-Signature|X-Goog-Signature)=[A-Za-z0-9%]{16,}",
    "private_key": rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
}


def git(*args, **kwargs):
    return subprocess.check_output(["git", *args], cwd=ROOT, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--private-output", type=Path, required=True)
    args = parser.parse_args()
    private = args.private_output.resolve()
    assert not private.is_relative_to(ROOT)
    compiled = {name: re.compile(value) for name, value in PATTERNS.items()}
    objects = {}
    for line in git("rev-list", "--objects", "--all").decode().splitlines():
        oid, _, name = line.partition(" ")
        objects.setdefault(oid, name)
    payload = ("\n".join(objects)+"\n").encode()
    metadata = subprocess.run(["git", "cat-file", "--batch-check"], cwd=ROOT, input=payload, capture_output=True, check=True).stdout
    total = sum(int(line.split()[2]) for line in metadata.splitlines() if line.split()[1] == b"blob")
    assert total < 1 << 30, "Use streaming review above one GiB"
    output = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input=payload, capture_output=True, check=True).stdout
    cursor, blobs = 0, 0
    findings, notebook_outputs = [], []
    for oid, path in objects.items():
        end = output.index(b"\n", cursor)
        header = output[cursor:end].split()
        size = int(header[2])
        data = output[end+1:end+1+size]
        cursor = end+1+size+1
        if header[1] != b"blob":
            continue
        blobs += 1
        for kind, pattern in compiled.items():
            if pattern.search(data):
                findings.append({"scope": "git_history", "object": oid, "path": path, "kind": kind})
        if path.endswith(".ipynb"):
            try:
                nb = json.loads(data)
                counts = sum(len(cell.get("outputs", [])) for cell in nb.get("cells", []))
                embedded = b'"image/png"' in data or b'"image/jpeg"' in data
                if counts or embedded:
                    notebook_outputs.append({"object": oid, "path": path, "output_entries": counts, "embedded_image_mime": embedded})
            except (ValueError, UnicodeError):
                notebook_outputs.append({"object": oid, "path": path, "unparseable": True})
    tracked = git("ls-files", "-z").decode().split("\0")[:-1]
    for path in tracked:
        source = ROOT / path
        if not source.is_file():
            continue
        data = source.read_bytes()
        for kind, pattern in compiled.items():
            if pattern.search(data):
                findings.append({"scope": "tracked_worktree", "path": path, "kind": kind})
    env_path = ROOT / ".env"
    env_report = {"exists": env_path.exists(), "tracked": ".env" in tracked, "values_disclosed": False,
                  "handled_as": "DO_NOT_DELETE; not included in any backup payload"}
    result = {"passed": not findings and not env_report["tracked"] and not notebook_outputs,
              "all_refs_history_blobs_checked": blobs, "history_uncompressed_bytes": total,
              "tracked_files_checked": len(tracked), "secret_findings": findings,
              "historical_notebook_outputs_requiring_review": notebook_outputs, "local_credentials": env_report,
              "source_commit": git("rev-parse", "HEAD").decode().strip(),
              "scope": "Pattern scan of all reachable Git objects and tracked working files; not a guarantee against every possible secret or personal-data format",
              "patterns_sha256": hashlib.sha256(json.dumps({name: value.decode() for name, value in PATTERNS.items()}, sort_keys=True).encode()).hexdigest()}
    private.parent.mkdir(parents=True, exist_ok=True)
    private.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in {"secret_findings", "historical_notebook_outputs_requiring_review"}} | {
        "secret_finding_count": len(findings), "historical_notebook_review_count": len(notebook_outputs)}))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
