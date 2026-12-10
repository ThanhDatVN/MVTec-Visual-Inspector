"""Collect bounded stage receipts without traversing prediction/key or fitted-bank sidecars."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import modal
from modal.exception import NotFoundError
from modal_baseline import results


def metadata_names(remote, categories, listdir):
    """Never enumerate the thousands of nested image checkpoints or prediction files."""
    scopes = ["", "attempts", "started", *categories]

    def scan(scope):
        path = remote + ("/" + scope if scope else "")
        for attempt in range(3):
            try:
                entries = listdir(path, recursive=False)
                break
            except NotFoundError:
                if scope:
                    return []
                raise
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)
        names = []
        for entry in entries:
            name = entry.path.removeprefix(remote.lstrip("/") + "/").removeprefix(remote + "/")
            parts = PurePosixPath(name).parts
            assert ".." not in parts
            top = len(parts) == 1 and name in ("calls.json", "result.json", "status.json", "ledger.jsonl", "spawn-intents.json", "controller-state.json", "bridge.json")
            receipt = len(parts) == 2 and parts[0] in ("attempts", "started") and name.endswith(".json")
            category = len(parts) == 2 and parts[0] in categories and parts[1] in ("query.json", "profile.json", "evaluation.json")
            if top or receipt or category:
                names.append(name)
        return names

    with ThreadPoolExecutor(max_workers=8) as pool:
        return sorted({name for names in pool.map(scan, scopes) for name in names})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--app-id")
    args = parser.parse_args()
    assert Path(args.study).name == args.study
    root = Path("reports/studies/modal") / args.study
    launch = json.loads((root / "launch.json").read_text())
    account = launch["payload"]["contract"]["account"]
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(account)
    remote = launch["remote_directory"]
    names = metadata_names(remote, launch["payload"]["contract"].get("categories", []), results.listdir)

    def collect(name):
        raw = b"".join(results.read_file(remote + "/" + name))
        assert len(raw) <= 4 << 20
        if name.endswith(".json"):
            json.loads(raw)
        target = (Path("artifacts/modal") / args.study if name.endswith(".jsonl") else root) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(collect, names))
    if args.final:
        call = modal.FunctionCall.from_id(launch["call_id"])
        result = call.get(timeout=0)
        assert result["status"] in ("completed", "failed") and args.app_id
        graph = call.get_call_graph()

        def terminal(node):
            return node.status.name in ("SUCCESS", "FAILURE", "TERMINATED", "CANCELLED") and all(terminal(c) for c in node.children)

        assert all(terminal(node) for node in graph)
        sources = {**launch["payload"]["sources"], **launch.get("execution_sources", {})}
        checks = {n: hashlib.sha256((Path("scripts") / n).read_bytes()).hexdigest() == h for n, h in sources.items()}
        assert all(checks.values())
        stopped = subprocess.run([sys.executable, "-m", "modal", "app", "stop", args.app_id], capture_output=True, text=True, check=False)
        output = stopped.stdout + stopped.stderr
        assert stopped.returncode == 0 or "App is already stopped." in output
        apps = json.loads(subprocess.check_output([sys.executable, "-m", "modal", "app", "list", "--json"], text=True))
        apps = [a for a in apps if a["app_id"] == args.app_id]
        assert not any(int(a["tasks"]) for a in apps)
        receipt = {"captured_at_utc": datetime.now(timezone.utc).isoformat(), "account": account, "root_call_id": launch["call_id"],
                   "root_call": result, "apps": apps, "source_checks": checks,
                   "shutdown": {"app_id": args.app_id, "exit_code": stopped.returncode, "output": output.strip()},
                   "billing": dataclasses.asdict(modal.Workspace.from_context().billing.summary())}
        (root / "final-billing-and-apps.json").write_text(json.dumps(receipt, indent=2, default=str) + "\n")
        ledger = [json.loads(s) for s in (Path("artifacts/modal") / args.study / "ledger.jsonl").read_text().splitlines()]
        attempts = [json.loads(p.read_text()) for p in (root / "attempts").glob("*.json")]
        stages = {r["stage"] for r in attempts}
        actions = {p.stem for p in (root / "attempts").glob("*.json")}
        unmatched = [r for r in ledger if "controller" not in r["action"] and r["action"] not in stages and r["action"] not in actions]
        budget = {"cap_usd": launch["payload"]["contract"]["budget_usd"], "held_reservations_usd": sum(r["reserved_usd"] for r in ledger),
                  "attempts": attempts, "reservations_without_attempt_receipt": unmatched,
                  "measured_active_usd": {s: sum(r["seconds"] * r["hourly_usd"] / 3600 for r in attempts if r["status"] == s) for s in ("completed", "failed")},
                  "scope": "Worker active estimate excludes controller/startup/storage/egress, not an invoice"}
        (root / "budget-ledger.json").write_text(json.dumps(budget, indent=2) + "\n")
    print(json.dumps({"study": args.study, "metadata_files": len(names), "final": args.final}))


if __name__ == "__main__":
    main()
