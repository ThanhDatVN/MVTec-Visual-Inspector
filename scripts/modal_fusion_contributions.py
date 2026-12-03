"""Pixel accounting for a fixed diagnostic threshold; no mask selection."""


def contribution_counts(cnn, control, candidate, truth, threshold=1.):
    import numpy as np

    if not (cnn.shape == control.shape == candidate.shape == truth.shape):
        raise ValueError('unaligned diagnostic maps')
    if any(not np.isfinite(x).all() for x in (cnn, control, candidate)):
        raise ValueError('nonfinite diagnostic maps')
    if np.any(control < cnn) or np.any(candidate < cnn):
        raise ValueError('source max composition is not monotone over CNN')
    active = {k: x >= threshold for k, x in (('cnn', cnn), ('control', control), ('candidate', candidate))}
    sets = {**active, 'dino_extra': active['control'] & ~active['cnn'],
            'pca_extra': active['candidate'] & ~active['cnn'],
            'control_only': active['control'] & ~active['candidate'],
            'candidate_only': active['candidate'] & ~active['control']}
    out = {'positive_pixels': int(truth.sum()), 'negative_pixels': int((~truth).sum())}
    for name, mask in sets.items():
        out[name + '_tp'] = int((mask & truth).sum())
        out[name + '_fp'] = int((mask & ~truth).sum())
    return out
