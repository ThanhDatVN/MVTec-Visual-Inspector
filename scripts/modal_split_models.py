"""Original A100 PCA and H100 mining inference; no cross-GPU substitution."""
from __future__ import annotations

from modal_full_models import category_index


def mining_models(bundles, cat, sources):
    from modal_full_models import teacher_models

    teacher, net, _fitted, hm, _pca = teacher_models(bundles, cat, sources)
    return teacher, net, hm


def mining_predict(models, image):
    import numpy as np
    import torch
    from modal_context_reconstruction import native_groups, token_scores
    from modal_round7_nn import nn_map

    teacher, net, hm = models
    groups, grid, native, padded, _ = native_groups(teacher, image, hm["teacher_layers"])
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        value = nn_map(token_scores(groups, net(groups))[0].cpu().numpy(), grid, padded, native)
    return {"hm": (value / hm["p95"]).astype(np.float32)}


def pca_models(bundles, cat, sources):
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_head_common import verified
    from modal_round14_common import read, sha

    assert "A100" in torch.cuda.get_device_name() and torch.cuda.get_device_properties(0).total_memory > 75 * 2**30
    teacher = setup({"prepared": bundles["checkpoint"], "sources": sources}).requires_grad_(False)
    root, pca = category_index(bundles["pca"], cat)
    path = root / cat / "banks/pca/pca.npz"
    fit = read(path.parent / "fit.json")
    assert sha(path) == fit["sha256"] and verified(path, fit["key"])
    with np.load(path, allow_pickle=False) as z:
        fitted = [(torch.as_tensor(z[f"mean{i}"].copy(), device="cuda"),
                   torch.as_tensor(z[f"basis{i}"].copy(), device="cuda")) for i in (0, 1)]
    return teacher, fitted, pca


def pca_predict(models, image):
    import numpy as np
    from modal_dinov3_7b_maps import score

    teacher, fitted, pca = models
    layers, _ = score(teacher, image, fitted, {"query_chunk": 512})
    norm = pca["normalization"]
    combined = sum(value / scale for value, scale in zip(layers, norm["layer_p95"])) / 2 / norm["aggregate_p95"]
    return {"pca": combined.astype(np.float32)}
