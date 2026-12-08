"""Hash local research assets into a private manifest without uploading/deleting.

The input file inventory is metadata-only. Runtime environments, download blocks
and render/restore caches are excluded from this content scan. Credentials are
never opened. No entry is authorized for deletion by this tool.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["artifact_id", "filename", "original_path", "bytes", "sha256", "role", "experiment_id", "storage_platform",
          "remote_url", "revision", "access", "reproducibility", "upload_status", "verification_status", "restore_method",
          "local_delete_allowed", "cleanup_class", "duplicate_content_of", "error"]


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            checksum.update(block)
    return checksum.hexdigest()


def excluded(row):
    path = row["path_relative"]
    return row["role"] in {"credential_container", "environment_or_cache", "git_history", "download_blocks"} or any(
        path.startswith(prefix) for prefix in ("artifacts/reports/", "artifacts/research/hf-backup/readback/", ".vscode/")) or "/__pycache__/" in path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive_root.resolve()
    assert not archive.is_relative_to(ROOT)
    manifest = archive / "MANIFEST"
    with (manifest / "FILE_INVENTORY.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if not excluded(row)]
    rows.sort(key=lambda row: int(row["size_bytes"]), reverse=True)
    totals, by_role, duplicates = Counter(), Counter(), {}
    gold = {"mvi-ad2-global-sum10-ungated-seed0-20261208.tar.gz": "b313e1369fdb19df4e6af1487d5347a3be6c9edc79b0bb315a17510f4449f468",
            "mvi-ad2-global-sum10-seed0-20261207.tar.gz": "2525e75b62ff752ff012092acf209e787b8aed1fd6e94b971b199f9f0c6bc53e"}
    failures, verified_gold = [], []
    started, last = time.monotonic(), time.monotonic()
    target = manifest / "ARTIFACT_MANIFEST.csv"
    with target.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            relative = Path(row["path_relative"])
            path = ROOT / relative
            output = {"artifact_id": "LOCAL-"+hashlib.sha256(relative.as_posix().encode()).hexdigest()[:20],
                      "filename": path.name, "original_path": relative.as_posix(), "bytes": row["size_bytes"], "sha256": "",
                      "role": row["role"], "experiment_id": next((part for part in relative.parts if part.startswith("round")), "UNMAPPED_REQUIRES_PROVENANCE_REVIEW"),
                      "storage_platform": "PROPOSED_PRIVATE_ARTIFACT_ARCHIVE", "remote_url": "", "revision": "",
                      "access": "PRIVATE_OR_LICENSE_RESTRICTED", "reproducibility": row["reproducibility"], "upload_status": "NOT_UPLOADED_BY_THIS_TASK",
                      "verification_status": "REMOTE_UNVERIFIED", "restore_method": "Owner-approved archive download and SHA verification required",
                      "local_delete_allowed": False, "cleanup_class": row["cleanup_class"], "duplicate_content_of": "", "error": ""}
            if row["tracked_in_git"] == "True":
                output.update(storage_platform="EXISTING_GITHUB_SOURCE", access="ALREADY_PUBLIC_PENDING_CURRENT_REVIEW",
                              remote_url="https://github.com/ThanhDatVN/MVTec-Visual-Inspector/blob/0e7a900111d716c34ff12ed01acf28a34ef27faa/"+relative.as_posix(),
                              revision="0e7a900111d716c34ff12ed01acf28a34ef27faa", upload_status="PUBLISHED_STARTING_REVISION",
                              verification_status="PINNED_GIT_RESTORE_CHECK_PENDING", restore_method="Clone pinned commit; observe .gitattributes for exact frozen bytes")
            try:
                before = path.stat()
                output["sha256"] = digest(path)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise OSError("FILE_CHANGED_DURING_HASH")
                key = (output["sha256"], before.st_size)
                if key in duplicates:
                    output["duplicate_content_of"] = duplicates[key]
                    totals["duplicate_bytes"] += before.st_size
                else:
                    duplicates[key] = output["artifact_id"]
                    totals["unique_content_bytes"] += before.st_size
                if path.name in gold:
                    assert output["sha256"] == gold[path.name], "SUBMISSION_DIGEST_MISMATCH"
                    verified_gold.append(path.name)
                    output["verification_status"] = "LOCAL_SUBMISSION_SHA_MATCHES_FROZEN_CLOUD_READBACK;_NEW_ARCHIVE_REMOTE_PENDING"
                totals["files_hashed"] += 1
                totals["bytes_hashed"] += before.st_size
                by_role[row["role"]] += before.st_size
            except (OSError, AssertionError) as exc:
                output["verification_status"] = "UNVERIFIED_DO_NOT_DELETE"
                output["error"] = type(exc).__name__+":"+str(exc)[:160]
                failures.append({"path": relative.as_posix(), "error_type": type(exc).__name__})
            writer.writerow(output)
            if time.monotonic()-last > 25 or path.name in gold:
                stream.flush()
                print(json.dumps({"hashed_files": totals["files_hashed"], "hashed_gb": round(totals["bytes_hashed"]/1e9, 2), "elapsed_seconds": round(time.monotonic()-started)}), flush=True)
                last = time.monotonic()
    summary = {"completed_at_utc": datetime.now(timezone.utc).isoformat(), "totals": dict(totals), "role_bytes": dict(by_role),
               "gold_submission_hashes_verified": verified_gold, "failures": failures, "remote_uploads": 0,
               "local_deletions_authorized": 0, "secret_files_read": 0, "elapsed_seconds": round(time.monotonic()-started, 2),
               "limits": "No claim that local hashes prove remote availability. Duplicate content is not deletion authorization."}
    (manifest / "artifact-hash-summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
