"""Normal-only native descriptor scorers; NumPy fit, no label-dependent choices."""

from __future__ import annotations

import numpy as np


def fit_pca(x, explained_variance=.99):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) < 3 or not np.isfinite(x).all():
        raise ValueError('invalid normal matrix')
    mu = x.mean(0)
    xc = x - mu
    cov = xc.T @ xc / (len(x) - 1)
    values, vectors = np.linalg.eigh(cov)
    values, vectors = np.maximum(values[::-1], 0), vectors[:, ::-1]
    if values.sum() <= 0:
        raise ValueError('degenerate normal covariance')
    rank = int(np.searchsorted(values.cumsum() / values.sum(), explained_variance)) + 1
    if not 0 < rank < x.shape[1]:
        raise ValueError('PCA has no nontrivial residual space')
    basis = vectors[:, :rank].copy()
    orthogonality = float(np.abs(basis.T @ basis - np.eye(rank)).max())
    probe = .37 * basis[:, 0] + .5 * vectors[:, rank]
    probe_score = float(np.square(probe - (probe @ basis) @ basis.T).sum())
    energy = float(np.trace(cov) - np.trace(basis.T @ cov @ basis))
    expected = float(values[rank:].sum())
    relative = abs(energy - expected) / max(1e-12, expected)
    if orthogonality > 1e-8 or abs(probe_score - .25) > 1e-8 or relative > 1e-8:
        raise ValueError('PCA numerical checks failed')
    return mu, basis, values, {'rank': rank, 'orthogonality_error': orthogonality,
          'probe_expected_025': probe_score, 'energy_relative_error': relative,
          'retained_variance': float(values[:rank].sum() / values.sum())}


def fit_oas(x):
    """OAS formula documented by sklearn; population covariance denominator n."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError('invalid normal covariance inputs')
    mu = x.mean(0)
    xc = x - mu
    cov = xc.T @ xc / len(x)
    d = x.shape[1]
    mean_variance = np.trace(cov) / d
    alpha = np.square(cov).mean()
    denominator = (len(x) + 1) * (alpha - mean_variance**2 / d)
    shrinkage = 1. if denominator <= 0 else min((alpha + mean_variance**2) / denominator, 1.)
    shrunk = (1 - shrinkage) * cov + shrinkage * mean_variance * np.eye(d)
    values, vectors = np.linalg.eigh(shrunk)
    if values[0] <= 0:
        raise ValueError('OAS covariance is not positive definite')
    whitener = vectors / np.sqrt(values)[None, :]
    error = float(np.abs(whitener.T @ shrunk @ whitener - np.eye(d)).max())
    if error > 1e-7:
        raise ValueError('OAS whitening check failed')
    return mu, whitener, shrunk, {'shrinkage': float(shrinkage),
          'condition_number': float(values[-1] / values[0]), 'whitening_error': error}


def squared_distances(x, centers):
    return np.maximum(np.square(x).sum(1)[:, None] + np.square(centers).sum(1)[None, :] - 2 * x @ centers.T, 0)


def cluster_normal(x, clusters=8, subset_size=8192, iterations=50, seed=0):
    """Seeded k-means++ on uniform subset; full matrix assigned after Lloyd fit."""
    x = np.asarray(x, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(x), min(subset_size, len(x)), replace=False))
    subset = x[indices]
    centers = [subset[int(rng.integers(len(subset)))]]
    for _ in range(1, clusters):
        distance = squared_distances(subset, np.asarray(centers)).min(1)
        if distance.sum() <= 0:
            raise ValueError('not enough distinct normal modes')
        centers.append(subset[rng.choice(len(subset), p=distance / distance.sum())])
    centers = np.asarray(centers)
    for _ in range(iterations):
        labels = squared_distances(subset, centers).argmin(1)
        if np.bincount(labels, minlength=clusters).min() == 0:
            raise ValueError('empty normal cluster')
        centers = np.asarray([subset[labels == k].mean(0) for k in range(clusters)])
    labels = squared_distances(x, centers).argmin(1)
    return centers, labels, indices


def residual_scores(x, mean, basis):
    xc = np.asarray(x, dtype=np.float64) - mean
    return np.square(xc - (xc @ basis) @ basis.T).sum(1)
