"""Frozen inference-only components for the selected global seed0 submission recipe."""
from __future__ import annotations

from pathlib import Path

from modal_round14_common import read, sha


def category_index(bundle, cat):
    root = Path(bundle["directory"])
    assert sha(root / "index.json") == bundle["index_sha256"]
    index = read(root / "index.json")
    row = index["categories"][cat]
    assert sha(root / row["path"]) == row["sha256"]
    return root, read(root / row["path"])


def classic_models(bundle, cat):
    import numpy as np
    import torch
    from modal_bank_checkpoint import restore_fitted_bank
    from modal_head_common import verified

    from inspector.config import deep_merge, load_config
    from inspector.data.transforms import ImageTransform
    from inspector.models import build_model
    from inspector.models.patchcore import PatchCore
    from inspector.runner import model_kwargs, transform_from_config
    from inspector.utils.seed import seed_everything

    root, index = category_index(bundle, cat)
    seed_everything(0)
    torch.set_num_threads(4)
    models = {}
    for name, method, recipe in (("dino", "tiled_knn", "candidate-v5-component-dinov3hplus.yaml"),
                                 ("mask_cnn", "patchcore", "candidate-v3-patchcore-1280.yaml")):
        cfg = deep_merge(load_config("/workspace/configs/data/mvtec_ad2.yaml"),
                         load_config("/workspace/configs/recipes/" + recipe))
        model = build_model(method, transform_from_config(cfg), seed=0, device="cuda", **model_kwargs(cfg, method))
        bank = root / cat / "banks" / name
        if name == "dino":
            meta = read(bank / "meta.json")
            restore_fitted_bank(model, bank, expected_provenance=meta["provenance"])
        else:
            meta = read(bank / "bank-metadata.json")
            assert sha(bank / "bank.npz") == meta["sha256"] and verified(bank / "bank.npz", meta["key"])
            with np.load(bank / "bank.npz", allow_pickle=False) as z:
                state = {k: z[k].copy() for k in ("memory_bank", "bank_sources", "grid")}
            state.update({k: meta[k] for k in ("hparams", "transform", "stats")})
            model.load_state_dict(state)
        models[name] = model
    model = PatchCore(transform=ImageTransform(mode="none", long_side=None), backbone="wide_resnet50_2",
                      weights="IMAGENET1K_V1", layers=("layer2",), projection_dim=512,
                      bank_ratio=None, bank_size=10000, patch_pool=3, reweight=False,
                      query_chunk=1024, batch_size=1, feature_dtype="float16", device="cuda", seed=0)
    bank = root / cat / "banks/native_cnn"
    meta = read(bank / "bank-metadata.json")
    assert sha(bank / "bank.npz") == meta["bank_sha256"] and verified(bank / "bank.npz", meta["key"])
    with np.load(bank / "bank.npz", allow_pickle=False) as z:
        model.memory_bank = z["bank"].copy()
    model._bank_tensor, model._fitted = None, True
    models["native_cnn"] = model
    return models, index


def classic_predict(models, index, image):
    import cv2
    import numpy as np
    from ad2_e21_fusion import quarter

    from inspector.models.base import postprocess_map
    from inspector.postproc.binarize import MaskRule

    cv2.setNumThreads(4)
    native = (image.shape[1], image.shape[0])
    components = {}
    for name, model in models.items():
        prediction = model.predict_raw(image)
        assert prediction.native_size == native
        raw = prediction.raw_map.astype(np.float16).astype(np.float32)
        assert np.isfinite(raw).all()
        sigma = 0 if name == "native_cnn" else index["smoothing_sigma"]["tiled_knn" if name == "dino" else "patchcore"]
        value = postprocess_map(raw, input_size=prediction.input_size, native_size=native, sigma=sigma)
        if name == "native_cnn":
            value = cv2.GaussianBlur(value.astype(np.float32), (0, 0), 4.)
        components[name] = quarter(value) / index[{"dino": "dino_p95", "native_cnn": "native_cnn_p95", "mask_cnn": "legacy_cnn_p95"}[name]]
    base = np.maximum(components["dino"], components["native_cnn"])
    mask_map = np.maximum(components["dino"], components["mask_cnn"])
    full_mask_map = postprocess_map(mask_map, input_size=native, native_size=native, sigma=0.)
    policy = index["mask_policy"]
    binary = MaskRule(**policy["rule"]).apply(full_mask_map, policy["threshold"])
    assert base.dtype == np.float32 and np.isfinite(base).all() and binary.shape == image.shape[:2]
    return base, binary


def teacher_models(bundles, cat, sources):
    import numpy as np
    import torch
    from modal_dinov3_7b_maps import setup
    from modal_head_common import verified
    from modal_round4_features import backend_identity
    from modal_routing_gradient import networks

    hmroot, hm = category_index(bundles["hm"], cat)
    pcaroot, pca = category_index(bundles["pca"], cat)
    assert hm["deployment_seed"] == 0 and hm["teacher_layers"] == [9, 17, 25, 33]
    teacher = setup({"prepared": bundles["checkpoint"], "sources": sources}).requires_grad_(False)
    assert backend_identity() == hm["backend"]
    info = hm["weights"]
    path = hmroot / info["path"]
    assert sha(path) == info["sha256"] and verified(path, info["key"])
    net = networks(hm["decoder"])["mean_std"]
    with np.load(path, allow_pickle=False) as z:
        net.load_state_dict({k: torch.as_tensor(z[k].copy()) for k in net.state_dict()}, strict=True)
    net = net.cuda().eval().requires_grad_(False)
    path = pcaroot / cat / "banks/pca/pca.npz"
    fit = read(path.parent / "fit.json")
    assert sha(path) == fit["sha256"] and verified(path, fit["key"])
    with np.load(path, allow_pickle=False) as z:
        fitted = [(torch.as_tensor(z[f"mean{i}"].copy(), device="cuda"),
                   torch.as_tensor(z[f"basis{i}"].copy(), device="cuda")) for i in (0, 1)]
    return teacher, net, fitted, hm, pca


def teacher_predict(models, image):
    import numpy as np
    import torch
    from ad2_e21_fusion import quarter
    from modal_context_reconstruction import native_groups, token_scores
    from modal_round7_nn import nn_map

    from inspector.models.base import postprocess_map

    teacher, net, fitted, hm, pca = models
    groups, grid, native, padded, raw = native_groups(teacher, image, hm["teacher_layers"], anchor=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        mining = nn_map(token_scores(groups, net(groups))[0].cpu().numpy(), grid, padded, native)
    layers = []
    for li, (mean, basis) in enumerate(fitted):
        values, chunks = raw[li], []
        for start in range(0, len(values), 512):
            xc = values[start:start + 512].double() - mean
            residual = xc - (xc @ basis) @ basis.T
            chunks.append(residual.square().sum(1).float())
        scores = torch.cat(chunks).reshape(grid[1], grid[0]).cpu().numpy()
        full = postprocess_map(scores, input_size=padded, native_size=padded, sigma=0.)
        layers.append(quarter(full[:native[1], :native[0]]))
    norm = pca["normalization"]
    combined = sum(a / norm["layer_p95"][i] for i, a in enumerate(layers)) / 2 / norm["aggregate_p95"]
    result = {"pca": combined.astype(np.float32), "hm": (mining / hm["p95"]).astype(np.float32)}
    assert all(np.isfinite(a).all() for a in result.values())
    return result
