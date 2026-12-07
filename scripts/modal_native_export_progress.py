"""Read only directory/receipt counts for native export; never open prediction values."""
from __future__ import annotations

import json
import os
from pathlib import Path, PurePosixPath

import modal
from modal.exception import NotFoundError


def main():
    assert os.environ.get("MVI_MODAL_ACCOUNT") == "5"
    launch = json.loads(Path("reports/studies/modal/round52-native-export/launch.json").read_text())
    remote = launch["remote_directory"]
    volume = modal.Volume.from_name("mvi-research-results")

    def entries(relative):
        try:
            return volume.listdir(remote + "/" + relative, recursive=False)
        except NotFoundError:
            return []

    tails = {}
    for field in ("base", "pca", "hm"):
        tails[field] = sum(e.path.endswith(".npz") for e in entries("inputs/" + field + "/walnuts/maps"))
    rendered = 0
    for folder in entries("render-checkpoints"):
        name = PurePosixPath(folder.path).name
        rendered += sum(e.path.endswith(".json") for e in entries("render-checkpoints/" + name + "/images"))
    package = [{"name": PurePosixPath(e.path).name, "bytes": e.size}
               for e in entries("package") if not e.path.endswith("/")]
    try:
        status = modal.FunctionCall.from_id(launch["call_id"]).get(timeout=0)
    except TimeoutError:
        status = {"status": "in_progress"}
    print(json.dumps({"study": "round52-native-export", "input_last_category_maps_present": tails,
                      "expected_last_category_maps_each": 456, "native_images_checkpointed": rendered,
                      "expected_native_images": 4090, "package_files": package, "root": status,
                      "scope": "Presence/counts only; package presence does not qualify archive readiness"}))


if __name__ == "__main__":
    main()
