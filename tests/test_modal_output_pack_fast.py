import json

import numpy as np
import pytest

pytest.importorskip("modal")
from modal_bundle_io import unpack_indexed
from modal_head_common import save_npz
from modal_output_pack_fast import pack_records
from modal_round14_common import sha


def test_one_pass_pack_preserves_exact_arrays_and_rejects_changed_source(tmp_path):
    source = tmp_path / "source"
    path = source / "can/map.npz"
    value = np.arange(12, dtype=np.float32).reshape(3, 4)
    save_npz(path, {"base": value}, "key")
    row = {"id": "can/test_private/000.png", "native": [16, 12], "path": "can/map.npz", "key": "key",
           "sha256": sha(path), "validated": True, "input_sha256": "0" * 64}
    (source / "can/query.json").write_text(json.dumps({"passed": True, "model_identity": "frozen", "records": [row]}))
    out = tmp_path / "out"
    result = pack_records(source, out, ["can"], field="base", phase="private", model_identity="frozen")
    unpack_indexed(out / "outputs.tar", tmp_path / "unpacked", result["archive"]["index_sha256"])
    actual = next((tmp_path / "unpacked/can/maps").glob("*.npz"))
    np.testing.assert_array_equal(np.load(actual)["base"], value)
    path.write_bytes(b"bad source")
    with pytest.raises(AssertionError, match="checksum"):
        pack_records(source, tmp_path / "bad", ["can"], field="base", phase="private", model_identity="frozen")
