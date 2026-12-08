import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("modal")
from modal_component_models import NativePrediction


@pytest.mark.parametrize("raises", [False, True])
def test_native_context_does_not_change_legacy_context(monkeypatch, raises):
    settings = {"enabled": False, "warn": True}
    cuda = SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True))
    cudnn = SimpleNamespace(allow_tf32=True)

    def set_determinism(enabled, *, warn_only):
        settings.update(enabled=enabled, warn=warn_only)

    torch = SimpleNamespace(are_deterministic_algorithms_enabled=lambda: settings["enabled"],
                            is_deterministic_algorithms_warn_only_enabled=lambda: settings["warn"],
                            use_deterministic_algorithms=set_determinism,
                            backends=SimpleNamespace(cuda=cuda, cudnn=cudnn))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    def predict(image):
        assert settings == {"enabled": True, "warn": False}
        assert not cuda.matmul.allow_tf32 and not cudnn.allow_tf32
        if raises:
            raise ValueError("inference failed")
        return image

    model = NativePrediction(SimpleNamespace(predict_raw=predict))
    if raises:
        with pytest.raises(ValueError, match="inference failed"):
            model.predict_raw("image")
    else:
        assert model.predict_raw("image") == "image"
    assert settings == {"enabled": False, "warn": True}
    assert cuda.matmul.allow_tf32 and cudnn.allow_tf32
