"""Read only ungated export checkpoints and package sizes, without prediction values."""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath

import modal
from modal.exception import NotFoundError


def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    launch = json.loads(Path("reports/studies/modal/round72-ungated-finish/launch.json").read_text())
    volume, remote = modal.Volume.from_name("mvi-research-results"), launch["remote_directory"]

    def entries(relative):
        try:
            return volume.listdir(remote + "/" + relative, recursive=False)
        except NotFoundError:
            return []

    count = 0
    for folder in entries("render-checkpoints"):
        name = PurePosixPath(folder.path).name
        count += sum(e.path.endswith(".json") for e in entries("render-checkpoints/" + name + "/images"))
    package = [{"name": PurePosixPath(e.path).name, "bytes": e.size} for folder in ("package", "package-recovery") for e in entries(folder)]
    try:
        status = modal.FunctionCall.from_id(launch["call_id"]).get(timeout=0)
    except TimeoutError:
        status = {"status": "in_progress"}
    except Exception as exc:
        status = {"status": "raised", "type": type(exc).__name__, "message": str(exc)[:500]}
    print(json.dumps({"native_images_checkpointed": count, "expected": 4090, "package": package, "root": status,
                      "scope": "Presence/counts only; not archive qualification or private quality"}))


if __name__ == "__main__":
    main()
