"""Read back the private published Git bundle and verify a real restore."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from dotenv import dotenv_values
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import disable_progress_bars

from inspector.utils.hashing import hash_file

ROOT = Path(__file__).resolve().parents[1]


def main():
    disable_progress_bars()
    receipt = json.loads((ROOT / "reports/studies/modal/hf-research-backup.json").read_text())
    assert receipt["repo_id"] == "Datk4/MVTec-Visual-Inspector-research-backup" and receipt["private"]
    token = dotenv_values(ROOT / ".env", interpolate=False).get("HF_TOKEN")
    api = HfApi(token=token)
    assert api.repo_info(receipt["repo_id"], repo_type="dataset").private
    entry = receipt["bundle"]
    relative = Path(entry["path"])
    assert not relative.is_absolute() and ".." not in relative.parts and relative.suffix == ".bundle" and entry["bytes"] <= 100 << 20
    destination = ROOT / "artifacts/research/hf-backup/readback" / receipt["source_commit"][:12]
    bundle = Path(hf_hub_download(receipt["repo_id"], entry["path"], repo_type="dataset", revision=receipt["hf_commit"],
                               token=token, local_dir=destination))
    assert bundle.stat().st_size == entry["bytes"] and hash_file(bundle) == entry["sha256"]
    subprocess.run(["git", "bundle", "verify", str(bundle)], cwd=ROOT, capture_output=True, check=True)
    restored = destination / "restore-check"
    if not restored.exists():
        subprocess.run(["git", "clone", "--no-checkout", str(bundle), str(restored)], capture_output=True, check=True)
    head = subprocess.check_output(["git", "-C", str(restored), "rev-parse", "HEAD"], text=True).strip()
    assert head == receipt["source_commit"] and api.repo_info(receipt["repo_id"], repo_type="dataset").private
    result = {"passed": True, "private": True, "source_commit": head, "hf_commit": receipt["hf_commit"],
              "bundle_bytes": entry["bytes"], "downloaded_bundle_sha256": hash_file(bundle), "git_bundle_verified": True,
              "restored_head_matches": True, "raw_dataset_or_predictions_uploaded": False}
    (ROOT / "reports/studies/modal/hf-restore-verification.json").write_bytes((json.dumps(result, indent=2)+"\n").encode())
    print(json.dumps(result))


if __name__ == "__main__":
    main()
