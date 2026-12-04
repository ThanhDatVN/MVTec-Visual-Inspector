"""Native prefix-aware 7B features and explicit numerical-backend identity."""

from __future__ import annotations


def backend_identity():
    import timm
    import torch
    from modal_head_common import fingerprint

    row = {'gpu': torch.cuda.get_device_name(), 'capability': list(torch.cuda.get_device_capability()),
           'torch': str(torch.__version__), 'timm': str(timm.__version__), 'cuda': str(torch.version.cuda),
           'encoder_dtype': 'bfloat16', 'pca_dtype': 'float64', 'rope': 'bf16-rounded-periods-retained-fp32',
           'deterministic': torch.are_deterministic_algorithms_enabled(),
           'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32,
           'flash_sdp': torch.backends.cuda.flash_sdp_enabled(), 'mem_efficient_sdp': torch.backends.cuda.mem_efficient_sdp_enabled(),
           'math_sdp': torch.backends.cuda.math_sdp_enabled()}
    if 'H100' not in row['gpu'] or not row['deterministic'] or row['tf32_matmul'] or row['tf32_cudnn']:
        raise ValueError('registered exact H100 numerical backend required')
    return {'identity': fingerprint(row), 'configuration': row}


def prefix_features(model, image):
    import numpy as np
    import torch

    from inspector.data.transforms import ImageTransform

    h, w = image.shape[:2]
    padded = np.pad(image, ((0, (-h) % 16), (0, (-w) % 16), (0, 0)), mode='edge')
    ph, pw = padded.shape[:2]
    value = ImageTransform(mode='none', long_side=None).normalize_image(padded)
    tensor = torch.as_tensor(value[None], device='cuda', dtype=torch.bfloat16)
    with torch.inference_mode():
        pairs = model.forward_intermediates(tensor, indices=[38, 39], return_prefix_tokens=True,
                                           norm=True, output_fmt='NCHW', intermediates_only=True)
    npt = int(model.num_prefix_tokens)
    if getattr(model, 'cls_token', None) is None or npt < 1 or len(pairs) != 2:
        raise ValueError('encoder CLS/prefix contract not met')
    raw, cls = [], []
    for spatial, prefix in pairs:
        if tuple(spatial.shape) != (1, 4096, ph // 16, pw // 16) or tuple(prefix.shape) != (1, npt, 4096):
            raise ValueError('native spatial/prefix shape differs')
        raw.append(spatial[0].permute(1, 2, 0).reshape(-1, 4096))
        cls.append(prefix[0, 0])
    return raw, cls, (pw // 16, ph // 16), (w, h), (pw, ph), npt


def eig_fit(moment, tolerance=1e-8):
    import torch

    count, mean, m2 = moment
    covariance = m2 / (count - 1)
    values, vectors = torch.linalg.eigh(covariance)
    values, vectors = values.flip(0).clamp_min(0), vectors.flip(1)
    rank = int(torch.searchsorted(values.cumsum(0) / values.sum(), torch.tensor(.99, dtype=torch.float64, device='cuda'))) + 1
    if not 0 < rank < len(mean) or not bool(torch.isfinite(values).all()):
        raise ValueError('invalid PCA residual subspace')
    basis = vectors[:, :rank].contiguous()
    orthogonal = float((basis.T @ basis - torch.eye(rank, dtype=torch.float64, device='cuda')).abs().max())
    probe = .37 * basis[:, 0] + .5 * vectors[:, rank]
    probe_score = float((probe - (probe @ basis) @ basis.T).square().sum())
    energy = torch.trace(covariance) - torch.trace(basis.T @ covariance @ basis)
    expected = values[rank:].sum()
    error = float((energy - expected).abs() / expected.clamp_min(1e-12))
    if max(orthogonal, abs(probe_score - .25), error) > tolerance:
        raise ValueError('F64 PCA numerical gate failed')
    return mean, basis, values, {'normal_tokens': count, 'rank': rank, 'orthogonality_error': orthogonal,
                                'probe_expected_025': probe_score, 'energy_relative_error': error}


def paired_maps(model, image, fitted, chunk=512):
    import numpy as np
    import torch
    from ad2_e21_fusion import quarter

    from inspector.models.base import postprocess_map

    raw, cls, grid, native, padded, _ = prefix_features(model, image)
    maps = {}
    for arm in ('raw', 'cls'):
        maps[arm] = []
        for li, tokens in enumerate(raw):
            mean, basis = fitted[arm][li]
            parts = []
            for start in range(0, len(tokens), chunk):
                q = tokens[start:start + chunk].double()
                if arm == 'cls':
                    q = q - cls[li].double()
                xc = q - mean
                parts.append((xc - (xc @ basis) @ basis.T).square().sum(1).float())
            values = torch.cat(parts).reshape(grid[1], grid[0]).cpu().numpy()
            full = postprocess_map(values, input_size=padded, native_size=padded, sigma=0.)
            result = quarter(full[:native[1], :native[0]])
            if not np.isfinite(result).all() or np.ptp(result) <= 0:
                raise ValueError('constant/nonfinite native PCA map')
            maps[arm].append(result)
    return maps, native
