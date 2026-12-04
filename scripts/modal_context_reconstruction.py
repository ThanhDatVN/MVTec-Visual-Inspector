"""Native grouped feature reconstruction with a paired global/per-token mixer.

Independent compact implementation of positive-kernel attention and grouped reconstruction.
Technical references: Dinomaly2 arXiv:2510.17611v3 and its author code revision
d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17 (reviewed, not vendored).
"""

from __future__ import annotations


def positive_attention(q, k, v, eps=1e-8):
    import torch.nn.functional as F

    q, k, v = F.elu(q) + 1, F.elu(k) + 1, v
    return (q @ (k.transpose(-2, -1) @ v)) / ((q * k.sum(-2, keepdim=True)).sum(-1, keepdim=True) + eps)


def networks(cfg, input_dim=4096):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    width, heads = cfg["width"], cfg["heads"]
    if width % heads:
        raise ValueError("decoder width must divide heads")

    class Mixer(nn.Module):
        def __init__(self, contextual):
            super().__init__()
            self.contextual = contextual
            self.qkv = nn.Linear(width, 3 * width)
            self.out = nn.Linear(width, width)

        def forward(self, x):
            b, n, c = x.shape
            q, k, v = self.qkv(x).reshape(b, n, 3, heads, c // heads).permute(2, 0, 3, 1, 4).unbind(0)
            # F32 kernel statistics prevent long native sequences overflowing BF16 reductions.
            with torch.autocast(device_type=x.device.type, enabled=False):
                q, k, v = q.float(), k.float(), v.float()
                mixed = positive_attention(q, k, v, cfg["attention_eps"]) if self.contextual else F.silu(q) * torch.sigmoid(k) * v
            return self.out(mixed.transpose(1, 2).reshape(b, n, c).to(x.dtype))

    class Block(nn.Module):
        def __init__(self, contextual):
            super().__init__()
            self.norm1 = nn.LayerNorm(width)
            self.mix = Mixer(contextual)
            self.norm2 = nn.LayerNorm(width)
            self.ffn = nn.Sequential(nn.Linear(width, width * cfg["mlp_ratio"]), nn.GELU(),
                                     nn.Linear(width * cfg["mlp_ratio"], width))

        def forward(self, x):
            x = x + self.mix(self.norm1(x))
            return x + self.ffn(self.norm2(x))

    class Decoder(nn.Module):
        def __init__(self, contextual):
            super().__init__()
            p = cfg["dropout"]
            self.bottleneck = nn.Sequential(nn.Linear(input_dim, width), nn.GELU(), nn.Dropout(p),
                                            nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(p),
                                            nn.Linear(4 * width, width), nn.Dropout(p))
            self.blocks = nn.ModuleList([Block(contextual) for _ in range(cfg["blocks"])])
            self.outputs = nn.ModuleList([nn.Linear(width, input_dim) for _ in range(2)])

        def forward(self, groups):
            x = self.bottleneck((groups[0] + groups[1]) / 2)
            states = []
            for block in self.blocks:
                x = block(x)
                states.append(x)
            half = len(states) // 2
            # Reverse semantic depth: later decoder states reconstruct shallower teacher groups.
            hidden = [sum(states[half:]) / (len(states) - half), sum(states[:half]) / half]
            return [head(z) for head, z in zip(self.outputs, hidden)]

    control, candidate = Decoder(False), Decoder(True)
    for module in control.modules():
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02, a=-0.06, b=0.06)
            nn.init.zeros_(module.bias)
    candidate.load_state_dict(control.state_dict(), strict=True)
    return {"pointwise": control, "contextual": candidate}


def reconstruction_loss(groups, predictions):
    import torch.nn.functional as F

    return sum((1 - F.cosine_similarity(a.float().flatten(1), b.float().flatten(1))).mean()
               for a, b in zip(groups, predictions)) / len(groups)


def token_scores(groups, predictions):
    import torch.nn.functional as F

    return sum((1 - F.cosine_similarity(a.float(), b.float(), dim=-1)).clamp_min(0)
               for a, b in zip(groups, predictions)) / len(groups)


def native_groups(model, image, layers=(9, 17, 25, 33), anchor=False):
    import numpy as np
    import torch

    from inspector.data.transforms import ImageTransform

    h, w = image.shape[:2]
    padded = np.pad(image, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode="edge")
    ph, pw = padded.shape[:2]
    tensor = torch.as_tensor(ImageTransform(mode="none", long_side=None).normalize_image(padded)[None],
                             device="cuda", dtype=torch.bfloat16)
    indices = sorted(set(layers) | ({38, 39} if anchor else set()))
    # no_grad (rather than inference_mode) permits these frozen targets to enter decoder autograd.
    with torch.no_grad():
        values = model.forward_intermediates(tensor, indices=indices, norm=True, output_fmt="NCHW", intermediates_only=True)
        raw = {}
        for index, value in zip(indices, values):
            if tuple(value.shape) != (1, 4096, ph // 16, pw // 16):
                raise ValueError("teacher rectangular grid differs")
            raw[index] = value[0].permute(1, 2, 0).reshape(-1, 4096)
        groups = [(raw[layers[0]].float() + raw[layers[1]].float())[None] / 2,
                  (raw[layers[2]].float() + raw[layers[3]].float())[None] / 2]
    anchors = [raw[i] for i in (38, 39)] if anchor else None
    return groups, (pw // 16, ph // 16), (w, h), (pw, ph), anchors


def numerical_fixture(cfg):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    q, k, v = [torch.randn(2, 3, 7, 4, dtype=torch.float64, device="cuda") for _ in range(3)]
    weights = (F.elu(q) + 1) @ (F.elu(k) + 1).transpose(-2, -1)
    expected = (weights @ v) / (weights.sum(-1, keepdim=True) + cfg["attention_eps"])
    actual = positive_attention(q, k, v, cfg["attention_eps"])
    error = float((actual - expected).norm() / expected.norm())
    small = {**cfg, "width": 16, "heads": 4}
    nets = networks(small, input_dim=8)
    counts, remote = {}, {}
    for name, net in nets.items():
        net.cuda().eval()
        x = torch.randn(1, 7, 8, device="cuda", requires_grad=True)
        y = net([x, 0.7 * x])[0][0, 0].square().sum()
        gradient = torch.autograd.grad(y, x)[0]
        remote[name] = float(gradient[0, 1:].abs().max())
        counts[name] = sum(p.numel() for p in net.parameters())
    if counts["pointwise"] != counts["contextual"] or remote["pointwise"] != 0 or remote["contextual"] <= 1e-12:
        raise ValueError("context/parameter-matching fixture failed")
    if error > 1e-10:
        raise ValueError("linear/dense attention mismatch")
    return {"linear_dense_relative_error": error, "remote_gradients": remote, "fixture_parameter_counts": counts}
