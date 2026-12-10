"""Matched-parameter group routing and detached normal hard-mining gradients."""
from __future__ import annotations

import copy
import math

ARMS = ("mean_std", "split_std", "mean_hm", "split_hm")


def easy_weights(errors, fraction=.8, scale=.1):
    import torch

    if not 0 <= fraction < 1 or not 0 < scale <= 1 or errors.ndim != 2:
        raise ValueError("invalid hard-mining policy")
    count = math.floor(fraction * errors.shape[1])
    order = errors.detach().argsort(dim=1, stable=True)
    weights = torch.ones_like(errors, dtype=torch.float32)
    weights.scatter_(1, order[:, :count], scale)
    return weights.detach()


def hard_loss(groups, predictions, fraction=.8, scale=.1):
    import torch.nn.functional as F
    from modal_context_reconstruction import reconstruction_loss

    adjusted = []
    for f, p in zip(groups, predictions):
        value = p.float()
        error = 1 - F.cosine_similarity(f.float(), value, dim=-1)
        weights = easy_weights(error, fraction, scale)[..., None]
        adjusted.append(value.detach() + (value - value.detach()) * weights)
    return reconstruction_loss(groups, adjusted)


def project(groups, layer, route):
    import torch
    import torch.nn.functional as F

    if route == "mean":
        return layer((groups[0] + groups[1]) / 2)
    if route != "split" or layer.out_features % 2:
        raise ValueError("registered mean or equal split projection required")
    half = layer.out_features // 2
    return torch.cat((F.linear(groups[0], layer.weight[:half], layer.bias[:half]),
                      F.linear(groups[1], layer.weight[half:], layer.bias[half:])), dim=-1)


def networks(cfg, input_dim=4096):
    import torch.nn as nn
    from modal_context_reconstruction import networks as original_networks

    base = original_networks(cfg, input_dim)["pointwise"]

    class Routed(nn.Module):
        def __init__(self, source, route):
            super().__init__()
            self.bottleneck, self.blocks, self.outputs = source.bottleneck, source.blocks, source.outputs
            self.route = route

        def forward(self, groups):
            if self.route == "mean":
                x = self.bottleneck((groups[0] + groups[1]) / 2)
            else:
                x = project(groups, self.bottleneck[0], self.route)
                for module in self.bottleneck[1:]:
                    x = module(x)
            states = []
            for block in self.blocks:
                x = block(x)
                states.append(x)
            half = len(states) // 2
            hidden = [sum(states[half:]) / (len(states) - half), sum(states[:half]) / half]
            return [head(z) for head, z in zip(self.outputs, hidden)]

    result = {name: Routed(copy.deepcopy(base), name.split("_")[0]) for name in ARMS}
    reference = base.state_dict()
    assert all(list(net.state_dict()) == list(reference) for net in result.values())
    assert all((v == reference[k]).all() for net in result.values() for k, v in net.state_dict().items())
    return result


def loss_for(arm, groups, predictions, design):
    from modal_context_reconstruction import reconstruction_loss

    return hard_loss(groups, predictions, design["hard_fraction"], design["easy_gradient"]) if arm.endswith("_hm") else reconstruction_loss(groups, predictions)


def gpu_fixture(cfg):
    import torch
    import torch.nn.functional as F
    from modal_context_reconstruction import reconstruction_loss

    torch.manual_seed(22)
    groups = [torch.randn(1, 11, 8, device="cuda") for _ in range(2)]
    predictions = [torch.randn_like(g, requires_grad=True) for g in groups]
    baseline = reconstruction_loss(groups, predictions)
    base_grad = torch.autograd.grad(baseline, predictions)
    mined = hard_loss(groups, predictions)
    mined_grad = torch.autograd.grad(mined, predictions)
    grad_error = 0.
    for f, p, before, after in zip(groups, predictions, base_grad, mined_grad):
        weights = easy_weights(1 - F.cosine_similarity(f, p.detach(), dim=-1))
        grad_error = max(grad_error, float((after - before * weights[..., None]).abs().max()))
    assert float(mined) == float(baseline) and grad_error < 1e-7
    ties = easy_weights(torch.ones(1, 10, device="cuda"))
    assert torch.equal(ties[0, :8], torch.full((8,), .1, device="cuda")) and bool((ties[0, 8:] == 1).all())
    layer = torch.nn.Linear(8, 16, device="cuda", dtype=torch.float64)
    x = torch.randn(1, 11, 8, device="cuda", dtype=torch.float64)
    delta = torch.randn_like(x) * .2
    same_error = float((project([x, x], layer, "mean") - project([x, x], layer, "split")).abs().max())
    mean_change = float((project([x + delta, x - delta], layer, "mean") - project([x, x], layer, "mean")).abs().max())
    split_change = float((project([x + delta, x - delta], layer, "split") - project([x, x], layer, "split")).abs().max())
    assert same_error < 1e-12 and mean_change < 1e-12 and split_change > 1e-8
    torch.manual_seed(0)
    models = networks(cfg)
    counts = {n: sum(p.numel() for p in net.parameters()) for n, net in models.items()}
    assert set(counts.values()) == {6838784}
    return {"hard_loss_forward_absolute_error": float(abs(mined - baseline)), "prediction_gradient_max_abs_error": grad_error,
            "stable_tie_selection_passed": True, "equal_groups_projection_max_error": same_error,
            "antisymmetric_mean_change": mean_change, "antisymmetric_split_change": split_change,
            "parameter_counts": counts, "initial_state_keys_and_values_equal": True}
