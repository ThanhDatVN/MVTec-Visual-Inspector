"""Restore each classic supplier's own frozen arithmetic context."""
from __future__ import annotations

import os
from contextlib import contextmanager

from modal_full_models import classic_models as frozen_classic_models


@contextmanager
def native_backend():
    import torch

    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    before = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
              torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cuda.matmul.allow_tf32 = before[2]
        torch.backends.cudnn.allow_tf32 = before[3]


class NativePrediction:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def predict_raw(self, image):
        with native_backend():
            return self.model.predict_raw(image)


def classic_models(bundle, cat):
    models, index = frozen_classic_models(bundle, cat)
    models["native_cnn"] = NativePrediction(models["native_cnn"])
    return models, index
