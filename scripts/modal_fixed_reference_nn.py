"""Layer-shared original-space nearest references and explicit residual norms."""

from __future__ import annotations


def numpy_scores(query, bank, response, alpha_squared=1.0):
    import numpy as np

    q, b, u = [np.asarray(a, dtype=np.float64) for a in (query, bank, response)]
    q = q / np.linalg.norm(q, axis=2, keepdims=True)
    b = b / np.linalg.norm(b, axis=2, keepdims=True)
    qf, bf = q.mean(0), b.mean(0)
    qf /= np.linalg.norm(qf, axis=1, keepdims=True)
    bf /= np.linalg.norm(bf, axis=1, keepdims=True)
    indices = ((qf[:, None] - bf[None]) ** 2).sum(2).argmin(1)
    delta = q - b[:, indices]
    n0, n1 = np.linalg.norm(delta, axis=2)
    corrected = delta[1] - (delta[1] @ u) @ u.T
    return {
        "indices": indices,
        "raw": (n0 + n1) / 2,
        "directional": (n0 + np.linalg.norm(corrected, axis=1)) / 2,
        "scalar": (n0 + alpha_squared**0.5 * n1) / 2,
    }


def unit_features(raw):
    import torch.nn.functional as F

    return [F.normalize(a.float(), dim=1) for a in raw]


def score_tokens(unit, banks, response, chunk=512):
    import torch
    import torch.nn.functional as F
    from modal_directional_residual import corrected_energy

    fused = F.normalize((banks[0] + banks[1]) / 2, dim=1).double()
    norm = fused.square().sum(1)[None]
    parts = {n: [] for n in ("raw", "directional", "deep", "references")}
    raw_energy, corrected_total = 0.0, 0.0
    for start in range(0, len(unit[0]), chunk):
        q = [a[start : start + chunk] for a in unit]
        query = F.normalize((q[0] + q[1]) / 2, dim=1).double()
        distances = query.square().sum(1, keepdim=True) + norm - 2 * query @ fused.T
        nearest = distances.argmin(1)
        d0, d1 = [v.double() - b[nearest].double() for v, b in zip(q, banks)]
        n0, energy = d0.square().sum(1).sqrt(), d1.square().sum(1)
        corrected = corrected_energy(d1, response)
        if bool((corrected > energy + 1e-10).any()):
            raise ValueError("projection increased nearest-reference residual energy")
        n1 = energy.sqrt()
        parts["raw"].append(((n0 + n1) / 2).float())
        parts["directional"].append(((n0 + corrected.sqrt()) / 2).float())
        parts["deep"].append(n1.float())
        parts["references"].append(nearest)
        raw_energy += float(energy.sum())
        corrected_total += float(corrected.sum())
    output = {n: torch.cat(v) for n, v in parts.items()}
    if not all(bool(torch.isfinite(v).all()) for v in output.values()):
        raise ValueError("nonfinite matched NN score")
    return output, {
        "raw_deep_energy": raw_energy / len(unit[0]),
        "directional_deep_energy": corrected_total / len(unit[0]),
    }
