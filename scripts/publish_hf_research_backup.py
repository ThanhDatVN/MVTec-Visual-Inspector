"""Back up a credential-audited Git snapshot to an explicitly private HF artifact repo."""
from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import CommitOperationAdd, HfApi

from inspector.utils.hashing import hash_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    api = HfApi(token=dotenv_values(ROOT / ".env", interpolate=False).get("HF_TOKEN"))
    user = api.whoami()["name"]
    assert user == "Datk4"
    repo = user + "/MVTec-Visual-Inspector-research-backup"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    assert api.repo_info(repo, repo_type="dataset").private
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    audit = json.loads((ROOT / "reports/studies/modal/git-publication-audit.json").read_text())
    assert audit["passed"] and audit["source_commit"] == commit
    folder = ROOT / "artifacts/research/hf-backup"
    folder.mkdir(parents=True, exist_ok=True)
    bundle = folder / (commit[:12] + ".bundle")
    if not bundle.exists():
        subprocess.run(["git", "bundle", "create", str(bundle), "HEAD"], cwd=ROOT, check=True, capture_output=True)
    subprocess.run(["git", "bundle", "verify", str(bundle)], cwd=ROOT, check=True, capture_output=True)
    receipt = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "repo_id": repo, "repo_type": "dataset", "private": True,
               "source_commit": commit, "bundle": {"path": "snapshots/" + bundle.name, "bytes": bundle.stat().st_size, "sha256": hash_file(bundle)},
               "contents": "Git source/docs/research receipts only. No .env, raw dataset, private prediction archive or vendor model weights.",
               "restore": "git clone <downloaded bundle file> MVTec-Visual-Inspector"}
    card = """---
pretty_name: MVTec Visual Inspector private research backup
license: mit
---

# Private research snapshot

This repository preserves Git bundles of source code, experiment configurations and research receipts.
It is a recovery copy for the project owner. It is not a benchmark dataset or pretrained model release.
Raw dataset images, credentials, vendor backbone weights and the 16.89 GB trial prediction archive are excluded.
The original dataset and model licenses still apply to separately acquired inputs.

See `latest.json` for source commit, bundle SHA256 and restore command.
The trial submission is documented in `reports/50-full-native-submission.md` inside the Git snapshot.
New experiments do not imply a verified improvement on the benchmark server.
"""
    info = api.create_commit(repo_id=repo, repo_type="dataset", commit_message="Back up research snapshot " + commit[:12], operations=[
        CommitOperationAdd(path_in_repo=receipt["bundle"]["path"], path_or_fileobj=str(bundle)),
        CommitOperationAdd(path_in_repo="latest.json", path_or_fileobj=(json.dumps(receipt, indent=2) + "\n").encode()),
        CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card.encode()),
    ])
    assert api.repo_info(repo, repo_type="dataset").private
    receipt.update(hf_commit=info.oid, url="https://huggingface.co/datasets/" + repo)
    target = ROOT / "reports/studies/modal/hf-research-backup.json"
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"repo_id": repo, "private": True, "source_commit": commit, "bundle_bytes": bundle.stat().st_size, "hf_commit": info.oid}))


if __name__ == "__main__":
    main()
