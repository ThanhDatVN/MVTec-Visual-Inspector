"""Rank-controlled normal PCA mixtures and paired directed/self ridge scorers."""
from __future__ import annotations


def local_rank(global_rank, components=4):
    rank = (global_rank + 1) // components - 1
    if components < 1 or rank < 1:
        raise ValueError("insufficient global rank for capacity-matched mixture")
    return rank


def fixed_eigenspace(moment, rank, lib):
    n, mean, m2 = moment
    if not 0 < rank < len(mean) or n <= rank:
        raise ValueError("invalid fixed-rank covariance")
    values, vectors = lib.linalg.eigh(m2 / (n - 1))
    basis = vectors[:, -rank:]
    basis = basis.contiguous() if hasattr(basis, "contiguous") else basis.copy()
    gram = basis.T @ basis
    identity = gram * 0
    identity[range(rank), range(rank)] = 1
    orth = float(lib.abs(gram - identity).max())
    probe = .37 * basis[:, 0] + .5 * vectors[:, 0]
    residual = probe - (probe @ basis) @ basis.T
    probe_error = abs(float((residual * residual).sum()) - .25)
    return mean, basis, {"rank": rank, "tokens": n, "orthogonality_error": orth, "probe_error": probe_error,
                         "variance_fraction": float(values[-rank:].sum() / values.sum())}


def parent_models(cat, p):
    import numpy as np
    import torch
    from modal_round14_common import sha

    source = p["normal_parent"]["categories"][cat]
    path = source["saved_fitted"]["path"]
    assert sha(path) == source["saved_fitted"]["sha256"]
    models, nuisance = {}, {}
    ranks = p["contract"]["normal_ranks"][cat]
    with np.load(path, allow_pickle=False) as z:
        for layer in ("38", "39"):
            nuisance[layer] = torch.as_tensor(z["nuisance" + layer].copy(), device="cuda")
        for name, key, project in (("global_raw", "raw", False), ("global_debiased_fixed", "debiased", True), ("global_debiased_ev99", "debiased", True)):
            spaces = []
            for li, layer in enumerate(("38", "39")):
                basis = z[key + layer + "_basis"].copy()
                expected = ranks["raw" if key == "raw" else "expanded"][li]
                assert basis.shape == (4096, expected)
                use = ranks["raw"][li] if name == "global_debiased_fixed" else expected
                spaces.append([(torch.as_tensor(z[key + layer + "_mean"].copy(), device="cuda"), torch.as_tensor(basis[:, :use].copy(), device="cuda"))])
            models[name] = {"kind": "pca", "project": project, "spaces": spaces}
        for name, source_layer in (("self", "17"), ("directed", "33")):
            models[name] = {"kind": "ridge", "source": source_layer, "weights":
                            tuple(torch.as_tensor(z[name + "_" + key].copy(), device="cuda") for key in ("mx", "my", "a", "b"))}
    moment_path = source["saved_moments"]["path"]
    assert sha(moment_path) == source["saved_moments"]["sha256"]
    expanded, checks = [], []
    with np.load(moment_path, allow_pickle=False) as z:
        for li, layer in enumerate(("38", "39")):
            moment = (int(z["late" + layer + "_count"]), torch.as_tensor(z["late" + layer + "_mean"].copy(), device="cuda"),
                      torch.as_tensor(z["late" + layer + "_m2"].copy(), device="cuda"))
            mean, basis, check = fixed_eigenspace(moment, ranks["expanded"][li], torch)
            expanded.append((mean, basis))
            checks.append(check)
    models["raw_expanded"] = {"kind": "pca", "project": False, "spaces": [[space] for space in expanded]}
    return models, nuisance, {"raw_expanded": checks}


def residuals(raw, models, nuisance, grid, dtype):
    import numpy as np

    values = {layer: a.to(dtype) for layer, a in raw.items()}
    projected = {layer: values[layer] - (values[layer] @ q.to(dtype)) @ q.to(dtype).T for layer, q in nuisance.items()}
    result = {}
    for name, model in models.items():
        if model["kind"] == "ridge":
            mx, my, a, b = [w.to(dtype) for w in model["weights"]]
            prediction = ((values[model["source"]] - mx) @ a) @ b + my
            error = (values["17"] - prediction).square().sum(-1)
            result[name] = error.float().reshape(1, 1, grid[1], grid[0]).cpu().numpy()
        else:
            layers = []
            for layer, spaces in zip(("38", "39"), model["spaces"]):
                x = projected[layer] if model["project"] else values[layer]
                components = []
                for mean, basis in spaces:
                    xc, u = x - mean.to(dtype), basis.to(dtype)
                    components.append((xc - (xc @ u) @ u.T).square().sum(-1).float().reshape(grid[1], grid[0]).cpu().numpy())
                layers.append(np.stack(components))
            result[name] = np.stack(layers)
        if not np.isfinite(result[name]).all() or np.any(result[name] < 0):
            raise ValueError("nonfinite or negative scorer residual")
    return result


def calibrated(raw, row, scales):
    from modal_local_subspaces import joint_minimum, to_quarter

    return (to_quarter(joint_minimum(raw, scales["layers"]), tuple(row["padded"]), tuple(row["native"])) / scales["aggregate"]).astype("float32")


def save_models(path, models, nuisance):
    import numpy as np

    arrays = {"Q" + layer: q.cpu().numpy() for layer, q in nuisance.items()}
    layout = {}
    for name, model in models.items():
        layout[name] = {k: v for k, v in model.items() if k not in ("spaces", "weights")}
        if model["kind"] == "ridge":
            arrays.update({name + "/" + key: value.cpu().numpy() for key, value in zip(("mx", "my", "a", "b"), model["weights"])})
        else:
            layout[name]["components"] = len(model["spaces"][0])
            for li, spaces in enumerate(model["spaces"]):
                for ci, (mean, basis) in enumerate(spaces):
                    prefix = f"{name}/{li}/{ci}/"
                    arrays.update({prefix + "mean": mean.cpu().numpy(), prefix + "basis": basis.cpu().numpy()})
    np.savez(path, **arrays)
    return layout


def load_models(path, layout):
    import numpy as np
    import torch

    models = {}
    with np.load(path, allow_pickle=False) as z:
        nuisance = {layer: torch.as_tensor(z["Q" + layer].copy(), device="cuda") for layer in ("38", "39")}
        for name, info in layout.items():
            models[name] = dict(info)
            if info["kind"] == "ridge":
                models[name]["weights"] = tuple(torch.as_tensor(z[name + "/" + k].copy(), device="cuda") for k in ("mx", "my", "a", "b"))
            else:
                models[name]["spaces"] = [[tuple(torch.as_tensor(z[f"{name}/{li}/{ci}/" + k].copy(), device="cuda") for k in ("mean", "basis"))
                                            for ci in range(info["components"])] for li in range(2)]
    return models, nuisance


def fit_local(model, cat, p, nuisance, forward):
    import torch
    from modal_local_subspaces import fit_centroids, nearest_centroids
    from modal_streaming_moments import merge_moments

    samples = {"local_raw": [], "local_debiased": []}
    for i, ident in enumerate(p["legacy"]["normal_ids"][cat]):
        raw, _, _ = forward(ident, "train")
        take = torch.randperm(len(raw["38"]), generator=torch.Generator(device="cpu").manual_seed(i))[:256].to("cuda")
        x = raw["38"][take].double()
        samples["local_raw"].append(x)
        q = nuisance["38"]
        samples["local_debiased"].append(x - (x @ q) @ q.T)
        if i % 16 == 0:
            print(f"{cat}: paired centroid sample {i + 1}/64", flush=True)
    centers, sampled_counts = {}, {}
    for name, values in samples.items():
        centers[name], sampled_counts[name] = fit_centroids(torch.cat(values), k=4, iterations=25, seed=0)
    del samples, raw, x
    moments = {name: [[None] * 4 for _ in range(2)] for name in centers}
    coverage = {name: [0] * 4 for name in centers}
    for i, ident in enumerate(p["legacy"]["normal_ids"][cat]):
        raw, _, _ = forward(ident, "train")
        values = {layer: raw[layer].double() for layer in ("38", "39")}
        for name in centers:
            x = values if name == "local_raw" else {layer: v - (v @ nuisance[layer]) @ nuisance[layer].T for layer, v in values.items()}
            labels = nearest_centroids(x["38"], centers[name])
            for ci in range(4):
                take = labels == ci
                if not bool(take.any()):
                    continue
                coverage[name][ci] += 1
                for li, layer in enumerate(("38", "39")):
                    moments[name][li][ci] = merge_moments(moments[name][li][ci], x[layer][take])
        if i % 16 == 0:
            print(f"{cat}: paired local covariance {i + 1}/64", flush=True)
    models, checks = {}, {}
    for name, layers in moments.items():
        assert min(coverage[name]) >= p["contract"]["centroids"]["minimum_original_coverage"]
        spaces, checks[name] = [], {"sampled_counts": sampled_counts[name], "original_coverage": coverage[name], "spaces": []}
        for li, row in enumerate(layers):
            fitted = []
            rank = local_rank(p["contract"]["normal_ranks"][cat]["raw"][li])
            assert rank == p["contract"]["normal_ranks"][cat]["local"][li]
            for moment in row:
                assert moment is not None and moment[0] >= p["contract"]["centroids"]["minimum_tokens_per_component"]
                mean, basis, check = fixed_eigenspace(moment, rank, torch)
                assert max(check["orthogonality_error"], check["probe_error"]) <= p["contract"]["normal_gate"]["pca_orthogonality_max"]
                fitted.append((mean, basis))
                checks[name]["spaces"].append(check)
            spaces.append(fitted)
        models[name] = {"kind": "pca", "project": name == "local_debiased", "spaces": spaces}
    return models, checks
