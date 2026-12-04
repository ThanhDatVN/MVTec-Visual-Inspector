"""Fixed-reference PCA residual correction and deterministic normal photometry."""

from __future__ import annotations


def photometric(image, kind):
    import numpy as np

    value = image.astype(np.float32)
    h, w = image.shape[:2]
    if kind in ("gain080", "gain120"):
        field = 0.8 if kind == "gain080" else 1.2
    elif kind == "gradient":
        field = (0.8 + 0.4 * np.linspace(0, 1, w, dtype=np.float32))[None, :, None]
    elif kind == "shadow":
        yy, xx = np.mgrid[:h, :w]
        field = (
            1 - 0.2 * np.exp(-0.5 * (((xx / w - 0.35) / 0.25) ** 2 + ((yy / h - 0.65) / 0.25) ** 2))
        )[..., None]
    elif kind == "local":
        field = np.ones((h, w, 1), dtype=np.float32)
        field[int(0.4 * h) : int(0.6 * h), int(0.4 * w) : int(0.6 * w)] = 0.75
    else:
        raise ValueError("unregistered photometric view")
    return np.rint(np.clip(value * field, 0, 255)).astype(np.uint8)


def explicit_residual(values, mean, basis):
    centered = values.double() - mean
    return centered - (centered @ basis) @ basis.T


def corrected_energy(residual, response_basis):
    remaining = residual - (residual @ response_basis) @ response_basis.T
    return remaining.square().sum(1)


def numpy_corrected_energy(residual, basis):
    """Independent NumPy checks of projection geometry without importing Torch."""
    import numpy as np

    r, u = np.asarray(residual, dtype=np.float64), np.asarray(basis, dtype=np.float64)
    if r.ndim != 2 or u.ndim != 2 or r.shape[1] != u.shape[0]:
        raise ValueError("residual/basis geometry mismatch")
    if (
        not np.isfinite(r).all()
        or not np.isfinite(u).all()
        or not np.allclose(u.T @ u, np.eye(u.shape[1]), atol=1e-10, rtol=0)
    ):
        raise ValueError("nonfinite data or nonorthonormal basis")
    return np.square(r - (r @ u) @ u.T).sum(1)
