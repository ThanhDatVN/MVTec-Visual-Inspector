"""Read durable image-checkpoint counts only; never open private prediction arrays."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath

import modal
from modal_baseline import results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    args = parser.parse_args()
    assert Path(args.study).name == args.study
    launch = json.loads((Path("reports/studies/modal") / args.study / "launch.json").read_text())
    assert os.environ.get("MVI_MODAL_ACCOUNT") == str(launch["payload"]["contract"]["account"])
    remote = launch["remote_directory"]
    counts = dict.fromkeys(launch["payload"]["contract"]["categories"], 0)
    for entry in results.listdir(remote, recursive=True):
        name = entry.path.removeprefix(remote.lstrip("/") + "/").removeprefix(remote + "/")
        parts = PurePosixPath(name).parts
        if len(parts) == 3 and parts[0] in counts and parts[1] == "image-checkpoints" and name.endswith(".json"):
            counts[parts[0]] += 1
    try:
        status = modal.FunctionCall.from_id(launch["call_id"]).get(timeout=0)
    except TimeoutError:
        status = {"status": "in_progress"}
    print(json.dumps({"study": args.study, "durable_images": sum(counts.values()), "categories": counts, "root": status}))


if __name__ == "__main__":
    main()
