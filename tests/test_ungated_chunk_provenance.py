import pytest
from server_verify_ungated_chunks_provenance import verify

from inspector.utils.hashing import hash_object
from test_server_render_provenance import fixture


def test_reused_native_files_bind_the_previous_renderer_and_input():
    doc, records, args = fixture()
    doc["selected_recipe"]["support_gate"] = "none"
    legacy = hash_object({"private_archives": args["archives"], "quality_sha256": args["quality_sha256"],
                          "input_manifest_sha256": args["manifest_sha256"], "renderer_sha256": "legacy", "environment": doc["environment"]})
    doc.update(legacy_renderer_sha256="legacy", legacy_render_identity=legacy)
    doc["records"][0]["reused_from_identity"] = legacy
    assert verify(doc, records, **args, legacy_renderer_sha256="legacy")["passed"]
    with pytest.raises(AssertionError):
        verify(doc, records, **args, legacy_renderer_sha256="different-old-renderer")
    doc["records"][0]["reused_from_identity"] = "wrong"
    with pytest.raises(AssertionError):
        verify(doc, records, **args, legacy_renderer_sha256="legacy")
