"""The old gated and new ungated archives cannot share a readiness label."""
import pytest
from server_verify_render_provenance import verify as old_verify
from server_verify_ungated_provenance import verify

from test_server_render_provenance import fixture


def test_recipe_identity_distinguishes_new_archive_from_frozen_trial():
    doc, records, args = fixture()
    with pytest.raises(AssertionError):
        verify(doc, records, **args)
    doc["selected_recipe"]["support_gate"] = "none"
    assert verify(doc, records, **args)["input_code_and_archive_members_bound"]
    with pytest.raises(AssertionError):
        old_verify(doc, records, **args)
    with pytest.raises(AssertionError):
        verify(doc, records, **{**args, "quality_sha256": "different-quality-proof"})
