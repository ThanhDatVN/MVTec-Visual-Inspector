"""Audit source publication without printing credential matches or artifact contents."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    commit = git("rev-parse", "HEAD").decode().strip()
    patterns = {"hf_token": rb"\bhf_[A-Za-z0-9]{25,}\b", "github_token": rb"\bgh[pousr]_[A-Za-z0-9]{30,}\b",
                "github_fine_grained": rb"\bgithub_pat_[A-Za-z0-9_]{35,}\b", "modal_key": rb"\b(?<!-)(?:ak|as)-[A-Za-z0-9_-]{20,}\b",
                "signed_grant": rb"(?:X-Amz-Signature|X-Goog-Signature)=[A-Za-z0-9%]{16,}",
                "private_key": rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"}
    compiled = {name: re.compile(value) for name, value in patterns.items()}
    findings = []
    tracked = git("ls-files", "-z").decode().split("\0")[:-1]
    for name in tracked:
        data = (ROOT / name).read_bytes()
        for kind, pattern in compiled.items():
            if pattern.search(data):
                findings.append({"scope": "working_tree", "path": name, "kind": kind})
    objects = {}
    for line in git("rev-list", "--objects", "HEAD", "--not", "origin/main").decode().splitlines():
        oid, _, name = line.partition(" ")
        objects.setdefault(oid, name)
    request = ("\n".join(objects) + "\n").encode()
    metadata = subprocess.run(["git", "cat-file", "--batch-check"], cwd=ROOT, input=request, capture_output=True, check=True).stdout
    total = sum(int(line.split()[2]) for line in metadata.splitlines() if line.split()[1] == b"blob")
    assert total <= 1 << 30, "Inspect oversized publication history separately"
    data = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input=request, capture_output=True, check=True).stdout
    cursor, blobs = 0, 0
    for oid in objects:
        end = data.index(b"\n", cursor)
        header = data[cursor:end].split()
        size = int(header[2])
        body = data[end+1:end+1+size]
        assert header[0].decode() == oid and len(body) == size
        cursor = end + 1 + size + 1
        if header[1] != b"blob":
            continue
        blobs += 1
        for kind, pattern in compiled.items():
            if pattern.search(body):
                findings.append({"scope": "new_history", "path": objects[oid], "kind": kind})
    checks = []
    context_path = ROOT / "reports/studies/modal/round64-ungated-export/launch.json"
    if context_path.exists():
        context = json.loads(context_path.read_text())["payload"]["context"]["files"]
        for row in context:
            if row["path"] not in tracked:
                continue
            current = hashlib.sha256((ROOT / row["path"]).read_bytes()).hexdigest()
            versioned = hashlib.sha256(git("show", "HEAD:" + row["path"])).hexdigest()
            checks.append({"path": row["path"], "working_matches_context": current == row["sha256"], "git_matches_context": versioned == row["sha256"]})
    references = []
    for study, field, paths in (
        ("round65-normal-recovery", "failed_parent", {"launch_sha256": "round62-normal-mechanisms/launch.json", "final_sha256": "round62-normal-mechanisms/final-billing-and-apps.json"}),
        ("round69-ungated-recovery", "failed_parent", {"launch_sha256": "round64-ungated-export/launch.json", "final_sha256": "round64-ungated-export/final-billing-and-apps.json"}),
        ("round69-ungated-recovery", "failed_driver", {"launch_sha256": "round67-ungated-chunks/launch.json", "final_sha256": "round67-ungated-chunks/final-billing-and-apps.json"}),
        ("round72-ungated-finish", "recovery_parent", {"launch_sha256": "round69-ungated-recovery/launch.json", "final_sha256": "round69-ungated-recovery/final-billing-and-apps.json"}),
        ("round77-early-exit-recovery", "failed_parent", {"launch_sha256": "round76-early-exit/launch.json", "final_sha256": "round76-early-exit/final-billing-and-apps.json"}),
    ):
        path = ROOT / "reports/studies/modal" / study / "launch.json"
        if path.exists():
            body = json.loads(path.read_text())["payload"][field]
            references += [("reports/studies/modal/" + relative, body[key]) for key, relative in paths.items()]
    path = ROOT / "reports/studies/modal/round68-matched-recovery/launch.json"
    if path.exists():
        references.append(("reports/studies/modal/round66-matched-native/launch.json", json.loads(path.read_text())["payload"]["failed_parent_launch_sha256"]))
    path = ROOT / "reports/studies/modal/round74-directed-normal/launch.json"
    if path.exists():
        payload = json.loads(path.read_text())["payload"]
        references += [("reports/studies/modal/round71-public-completion/local-candidates.json", payload["closed_linear_family_sha256"]),
                       ("reports/studies/modal/round73-additive-native/result.json", payload["closed_additive_sha256"])]
    path = ROOT / "reports/studies/modal/round75-directed-public/launch.json"
    if path.exists():
        payload = json.loads(path.read_text())["payload"]
        references += [("reports/studies/modal/round74-directed-normal/result.json", payload["normal_parent_result_sha256"]),
                       ("reports/studies/modal/round71-public-completion/local-candidates.json", payload["linear_control_sha256"])]
    # A checkout must retain the same frozen source bytes as the latest payloads.
    for study in ("round69-ungated-recovery", "round70-scorer-bridge", "round71-public-completion", "round72-ungated-finish", "round74-directed-normal",
                  "round75-directed-public", "round76-early-exit", "round77-early-exit-recovery"):
        path = ROOT / "reports/studies/modal" / study / "launch.json"
        if path.exists():
            references += [("scripts/" + name, digest) for name, digest in json.loads(path.read_text())["payload"]["sources"].items()]
    path = ROOT / "reports/studies/modal/round78-spatial-diffusion/replay.json"
    if path.exists():
        pinned = json.loads(path.read_text())["pinned"]
        references += [(name, pinned[key]) for name, key in (("scripts/research_spatial_diffusion.py", "evaluator"),
                       ("scripts/spatial_diffusion.py", "operator"), ("scripts/research_paired_aupro.py", "metric"),
                       ("scripts/research_native_float32.py", "storage_adapter"),
                       ("configs/experiments/modal/round78-spatial-diffusion-v1.json", "config"))]
    for name, digest in references:
        current = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        versioned = hashlib.sha256(git("show", "HEAD:" + name)).hexdigest()
        checks.append({"path": name, "working_matches_context": current == digest, "git_matches_context": versioned == digest})
    mismatches = [r for r in checks if not r["working_matches_context"] or not r["git_matches_context"]]
    result = {"source_commit": commit, "tracked_files_checked": len(tracked), "new_history_blobs_checked": blobs,
              "new_history_uncompressed_bytes": total, "secret_findings": findings,
              "context_metadata_files_checked": len(checks), "metadata_byte_mismatches": mismatches,
              "passed": not findings and not mismatches, "scope": "No credentials, raw datasets, weights or prediction archives are added by this audit"}
    target = (ROOT / args.output).resolve() if args.output else ROOT / "reports/studies/modal/git-publication-audit.json"
    assert target.is_relative_to(ROOT)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
