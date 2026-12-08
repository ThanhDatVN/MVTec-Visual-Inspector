import json

import numpy as np
import pytest

pytest.importorskip("modal")
from modal_bundle_io import unpack_indexed
from modal_head_common import save_npz
from modal_output_pack import pack_records
from modal_round14_common import sha


def test_output_pack_indexes_exact_keyed_maps_and_rejects_mutation(tmp_path):
    import pytest

    source, target = tmp_path / "source", tmp_path / "pack"
    path = source / "can/map.npz"
    save_npz(path, {"pca": np.ones((3, 4), np.float32)}, "k")
    row = {"id": "can/test_private/000.png", "native": [16, 12], "path": "can/map.npz",
           "key": "k", "sha256": sha(path), "input_sha256": "0" * 64}
    doc = {"passed": True, "model_identity": "fixed", "records": [row]}
    (source / "can/query.json").write_text(json.dumps(doc))
    result = pack_records(source, target, ["can"], field="pca", phase="private", model_identity="fixed")
    root = unpack_indexed(target / "outputs.tar", tmp_path / "out", result["archive"]["index_sha256"])
    assert root["images"] == 1 and root["model_identity"] == "fixed"
    path.write_bytes(b"mutated")
    with pytest.raises(ValueError, match="corrupt"):
        pack_records(source, tmp_path / "bad", ["can"], field="pca", phase="private", model_identity="fixed")
