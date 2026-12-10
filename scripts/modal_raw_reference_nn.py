"""Raw shared-reference NN scoring without loading a response basis."""

from __future__ import annotations


def score_raw_tokens(unit, banks, chunk=512):
    import torch
    import torch.nn.functional as F

    fused = F.normalize((banks[0] + banks[1]) / 2, dim=1).double()
    norm = fused.square().sum(1)[None]
    values, indices = [], []
    for start in range(0, len(unit[0]), chunk):
        q = [a[start : start + chunk] for a in unit]
        query = F.normalize((q[0] + q[1]) / 2, dim=1).double()
        distances = query.square().sum(1, keepdim=True) + norm - 2 * query @ fused.T
        nearest = distances.argmin(1)
        delta = [v.double() - b[nearest].double() for v, b in zip(q, banks)]
        values.append(((delta[0].square().sum(1).sqrt() + delta[1].square().sum(1).sqrt()) / 2).float())
        indices.append(nearest)
    raw, references = torch.cat(values), torch.cat(indices)
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("nonfinite raw NN score")
    return raw, references
