"""Qualify R61 after paired seeds and assemble a new immutable CPU export context."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

import numpy as np
from modal_export_context import allowed
from modal_stage_audit import closed
from server_selected_recipe import array, pack
from server_ungated_recipe import RECIPE, selected
from server_validate_bundle import finite_float16

from inspector.models.base import postprocess_map
from inspector.utils.hashing import hash_bytes, hash_file

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "reports/studies/modal"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    candidates = read(STUDIES / "round61-support-gates/candidates.json")
    replay = read(STUDIES / "round61-support-gates/replay.json")
    assert candidates["passed"] and candidates["seed0_winner"] == "ungated" and candidates["verdicts"]["ungated"]["eligible_seed0"]
    assert replay["passed"] and replay["identity"] == candidates["identity"]
    assert candidates["pinned"]["script"] == hash_file(ROOT / "scripts/research_support_gates.py")
    seeds, _ = closed("round63-support-seeds")
    assert seeds["result"]["passed"] and seeds["result"]["mode"] == "ungated"
    assert all(r["passed"] for r in [*seeds["result"]["all_eight_gates"].values(), *seeds["result"]["six_extension_gates"].values()])
    old = read(STUDIES / "full-deployment-public-quality.json")
    assert old["passed"] and hash_file(STUDIES / "full-deployment-public-quality.json") == candidates["pinned"]["proof"]
    # Bind the identical map sources and every normal tail, not just reported metrics.
    for cat, digest in candidates["pinned"]["tails"].items():
        assert digest == old["normal_tail_sha256"][cat] == hash_file(STUDIES / "round23-head-pack/staging" / cat / "index.json")
    parts = {f: pack(ROOT / f"artifacts/modal/output-packs/round44-{f}-public-pack/extracted") for f in ("base", "pca", "hm")}
    for field, (root, index, _) in parts.items():
        assert hash_file(root / "index.json") == candidates["pinned"]["packs"][field]
        assert index["model_identity"] == old["model_identities"][field]
    qualification = {"passed": True, "deployment_seed": 0, "selected_recipe": RECIPE, "seed_confirmation_passed": True,
                     "actual_native_public_passed": True, "categories": candidates["categories"],
                     "model_identities": old["model_identities"], "normal_tail_sha256": old["normal_tail_sha256"],
                     "macro_selected_native_f16": candidates["verdicts"]["ungated"]["macro"],
                     "candidate_result_sha256": hash_file(STUDIES / "round61-support-gates/candidates.json"),
                     "seed_confirmation_sha256": hash_file(STUDIES / "round63-support-seeds/result.json"),
                     "source_sha256": {n: hash_file(ROOT / "scripts" / n) for n in ("research_support_gates.py", "server_selected_recipe.py", "server_ungated_recipe.py", "modal_stage_audit.py")},
                     "private_quality_evaluated": False, "web_submitted": False, "final_method_declared": False}
    quality_path = STUDIES / "ungated-public-qualification.json"
    quality_path.write_bytes((json.dumps(qualification, indent=2) + "\n").encode())
    old_context = read(ROOT / "artifacts/private-export/native-export-context.json")
    paths = []
    for row in old_context["files"]:
        path = ROOT / row["path"]
        assert hash_file(path) == row["sha256"]
        paths.append(path)
    paths += [quality_path, STUDIES / "round61-support-gates/candidates.json", STUDIES / "round61-support-gates/replay.json",
              STUDIES / "round63-support-seeds/result.json", STUDIES / "round63-support-seeds/final-billing-and-apps.json"]
    fixtures = []
    fixture_root = ROOT / "artifacts/private-export/native-render-fixtures/ungated"
    fixture_root.mkdir(parents=True, exist_ok=True)
    for cat in qualification["categories"]:
        tail = read(STUDIES / "round23-head-pack/staging" / cat / "index.json")["tail"]
        rows = {f: doc[cat][0] for f, (_, _, doc) in parts.items()}
        assert len({r["id"] for r in rows.values()}) == 1
        values = {f: array(parts[f][0], rows[f], f) for f in parts}
        size = tuple(rows["base"]["native"])
        value = finite_float16(postprocess_map(selected(values["base"], values["pca"], values["hm"], tail), input_size=size, native_size=size, sigma=0.))
        path = fixture_root / (cat + ".npz")
        np.savez_compressed(path, **values)
        fixtures.append({"category": cat, "id": rows["base"]["id"], "native": size, "tail": tail,
                         "path": path.relative_to(ROOT).as_posix(), "sha256": hash_file(path), "native_float16_bytes_sha256": hash_bytes(value.tobytes())})
        paths.append(path)
    fixture_path = fixture_root / "fixtures.json"
    fixture_path.write_bytes((json.dumps(fixtures, indent=2) + "\n").encode())
    paths.append(fixture_path)
    assert len(set(paths)) == len(paths)
    files = [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": hash_file(path)} for path in paths]
    assert all(allowed(row["path"]) for row in files)
    archive = ROOT / "artifacts/private-export/ungated-export-context.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in paths:
            tar.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
    report = {"archive": archive.relative_to(ROOT).as_posix(), "sha256": hash_file(archive), "bytes": archive.stat().st_size,
              "files": files, "public_quality_sha256": hash_file(quality_path), "public_native_fixture_categories": 8, "private_gt_included": False}
    (ROOT / "artifacts/private-export/ungated-export-context.json").write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(json.dumps({k: v for k, v in report.items() if k != "files"}))


if __name__ == "__main__":
    main()
