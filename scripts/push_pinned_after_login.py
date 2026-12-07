"""Push one audited snapshot after the already-open manual Git login completes."""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import subprocess
import time
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = "https://github.com/ThanhDatVN/MVTec-Visual-Inspector.git"
BRANCH = "research/modal-improvements-20261202"
RECEIPT = ROOT / "artifacts/git-publication/queued-push.json"


def git(*args, network=False):
    env = os.environ.copy()
    env.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="false", GCM_GUI_PROMPT="false")
    for key in ("GIT_ASKPASS", "SSH_ASKPASS", "GCM_TRACE", "GCM_TRACE_SECRETS", "GIT_TRACE_CURL"):
        env.pop(key, None)
    return subprocess.run(["git", "-c", "credential.interactive=false", "-c", "credential.guiPrompt=false", "-c", "core.askPass=", *args],
                          cwd=ROOT, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=180 if network else 30)


def wait_process(pid, created_filetime, seconds):
    if not pid:
        return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE, *([ctypes.POINTER(wintypes.FILETIME)]*4)]
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x00101000, False, pid)
    if not handle:
        return True
    try:
        creation, end, system, user = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(end), ctypes.byref(system), ctypes.byref(user)):
            raise RuntimeError("Cannot verify the pending Git process identity")
        actual = (creation.dwHighDateTime << 32) | creation.dwLowDateTime
        if actual != created_filetime:
            return True
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            state = kernel.WaitForSingleObject(handle, 30000)
            if state == 0:
                return True
            if state != 258:
                raise RuntimeError("Unexpected pending Git wait status")
        return False
    finally:
        kernel.CloseHandle(handle)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--wait-pid", type=int, default=0)
    parser.add_argument("--wait-created-filetime", type=int, default=0)
    parser.add_argument("--hours", type=int, choices=(1, 6, 12), default=12)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert re.fullmatch(r"[0-9a-f]{40}", args.commit)
    assert git("remote", "get-url", "origin").stdout.strip() == ORIGIN
    assert git("cat-file", "-t", args.commit).stdout.strip() == "commit"
    snapshot_audit = ROOT / "artifacts/git-publication" / (args.commit+"-audit.json")
    audit_path = snapshot_audit if snapshot_audit.exists() else ROOT / "reports/studies/modal/git-publication-audit.json"
    audit = json.loads(audit_path.read_text())
    assert audit["passed"] and audit["source_commit"] == args.commit
    proof = git("show", args.commit+":reports/studies/modal/ungated-native-submission-summary.json")
    assert proof.returncode == 0 and json.loads(proof.stdout)["ready"]
    row = {"expected_commit": args.commit, "origin": ORIGIN, "branch": BRANCH, "manual_authentication_only": True,
           "created_at_utc": datetime.now(timezone.utc).isoformat(), "wait_pid": args.wait_pid, "wait_hours": args.hours,
           "force_push": False, "passed": False}

    def save(status, **fields):
        row.update(status=status, **fields)
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        temporary = RECEIPT.with_suffix(".partial")
        temporary.write_bytes((json.dumps(row, indent=2)+"\n").encode())
        temporary.replace(RECEIPT)

    if args.check:
        print(json.dumps({"snapshot_validated": True, "expected_commit": args.commit, "network_writes": 0}))
        return
    save("waiting_for_existing_manual_login")
    try:
        if not wait_process(args.wait_pid, args.wait_created_filetime, args.hours*3600):
            save("manual_login_wait_expired")
            return
        # Only the pinned commit is published, even if the workspace changes later.
        push = git("push", "--porcelain", "origin", args.commit+":refs/heads/"+BRANCH, network=True)
        if push.returncode:
            save("push_failed", exit_code=push.returncode, output=(push.stdout+push.stderr)[-2000:])
            return
        observed = git("ls-remote", "--heads", "origin", "refs/heads/"+BRANCH, network=True)
        remote = observed.stdout.split()[0] if observed.returncode == 0 and observed.stdout.split() else None
        save("pushed_and_verified" if remote == args.commit else "remote_verification_failed",
             passed=remote == args.commit, remote_commit=remote, finished_at_utc=datetime.now(timezone.utc).isoformat())
    except Exception as exc:
        save("failed", error=type(exc).__name__+":"+str(exc)[:1000])
    print(json.dumps(row))


if __name__ == "__main__":
    main()
