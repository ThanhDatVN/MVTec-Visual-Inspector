"""Read actual root-call status and descendant counts without trusting stale files."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import modal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    assert Path(args.study).name == args.study
    launch = json.loads((Path("reports/studies/modal") / args.study / "launch.json").read_text())
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(launch["payload"]["contract"]["account"])
    call = modal.FunctionCall.from_id(launch["call_id"])
    try:
        result = call.get(timeout=0)
    except TimeoutError:
        result = {"status": "in_progress"}
    except Exception as exc:
        result = {"status": "raised", "type": type(exc).__name__, "message": str(exc)[:400]}
    graph = call.get_call_graph()
    counts = Counter()

    def visit(node):
        counts[node.status.name] += 1
        for child in node.children:
            visit(child)

    for node in graph:
        visit(node)
    print(json.dumps({"study": args.study, "root": result, "call_status_counts": dict(counts)}))


if __name__ == "__main__":
    main()
