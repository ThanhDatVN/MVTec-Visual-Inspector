"""Array-library independent paired moments, orthogonal nuisance removal and RRR."""
from __future__ import annotations


def paired_moments(state, x, y):
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or not len(x):
        raise ValueError("aligned nonempty token matrices required")
    n, mx, my = len(x), x.mean(0), y.mean(0)
    xc, yc = x - mx, y - my
    xx, xy, yy = xc.T @ xc, xc.T @ yc, yc.T @ yc
    if state is None:
        return n, mx, my, xx, xy, yy
    old_n, old_x, old_y, old_xx, old_xy, old_yy = state
    total, dx, dy = old_n + n, mx - old_x, my - old_y
    factor = old_n * n / total
    return (total, old_x + dx * n / total, old_y + dy * n / total,
            old_xx + xx + dx[:, None] @ dx[None] * factor,
            old_xy + xy + dx[:, None] @ dy[None] * factor,
            old_yy + yy + dy[:, None] @ dy[None] * factor)


def project_moments(mean, covariance, basis):
    """Exactly transform mean/covariance under P=I-QQ.T without dense P."""
    if covariance.shape != (len(mean), len(mean)) or basis.shape[0] != len(mean):
        raise ValueError("covariance and projection dimensions differ")
    left = basis.T @ covariance
    corrected = covariance - basis @ left - left.T @ basis.T + basis @ (left @ basis) @ basis.T
    return mean - (mean @ basis) @ basis.T, (corrected + corrected.T) / 2


def reduced_rank(cxx, cxy, rank, ridge_fraction, lib):
    if cxx.ndim != 2 or cxx.shape[0] != cxx.shape[1] or cxy.shape[0] != len(cxx) or not 0 < rank <= min(cxy.shape):
        raise ValueError("valid covariance geometry and reduced rank required")
    ridge = ridge_fraction * cxx.trace() / len(cxx)
    ev, vectors = lib.linalg.eigh(cxx)
    whiten = vectors / lib.sqrt(ev + ridge)[None]
    u, singular, vh = lib.linalg.svd(whiten.T @ cxy, full_matrices=False)
    return whiten @ u[:, :rank], singular[:rank, None] * vh[:rank], ridge
