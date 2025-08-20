"""
Representational dissimilarity matrix (RDM) utilities.

This module contains routines for computing cross‑validated
representational dissimilarity matrices from multivariate neural data.
An RDM summarises the pairwise dissimilarity between neural response
patterns to different stimuli. By using cross‑validation (the
crossnobis estimator), we obtain an unbiased estimate of pattern
distance that is robust to noise and does not require arbitrary
normalisation of voxel variances. The code here is implemented
entirely in NumPy and does not depend on any deep learning library.

Notation
--------
We assume data are organised in an array with shape
``(n_runs, n_stimuli, n_voxels)``. Each entry ``data[r, s]`` is a
vector of voxel activations for run ``r`` and stimulus ``s``. Runs
should be independent (e.g. separate scanning sessions or cross
validation folds) so that noise is not correlated across them.

Functions
---------
``crossnobis_rdm`` : compute a cross‑validated RDM from fMRI data.
``rdm_from_features`` : compute an RDM from arbitrary feature vectors.
"""

from __future__ import annotations

import numpy as np
from typing import Iterable, Tuple

def _pairwise_indices(n: int) -> Iterable[Tuple[int, int]]:
    """Yield all pairs (i,j) with 0 <= i < j < n."""
    for i in range(n):
        for j in range(i + 1, n):
            yield i, j

def crossnobis_rdm(
    data: np.ndarray,
    even_runs: Iterable[int] | None = None,
    odd_runs: Iterable[int] | None = None,
    prewhiten: bool = False
) -> np.ndarray:
    """Compute a cross‑validated representational dissimilarity matrix.

    Parameters
    ----------
    data : ndarray, shape (n_runs, n_stimuli, n_voxels)
        Multivariate neural responses. Runs should be independent
        measurements of the same set of stimuli (e.g. different scan
        runs). Stimuli must appear in the same order across runs.
    even_runs : iterable of int, optional
        Indices of runs assigned to the first half of the split. If
        ``None`` (default), even indices (0, 2, 4, …) are used.
    odd_runs : iterable of int, optional
        Indices of runs assigned to the second half of the split. If
        ``None`` (default), odd indices (1, 3, 5, …) are used.
    prewhiten : bool, optional
        Whether to apply voxel prewhitening based on the pooled noise
        covariance estimate from the two halves. If ``False`` (default)
        distances are computed in native voxel space. Prewhitening
        requires at least 3 runs total to compute a covariance matrix.

    Returns
    -------
    rdm : ndarray, shape (n_stimuli, n_stimuli)
        Symmetric matrix of pairwise dissimilarities (squared
        crossnobis distances). Diagonal entries are zero by
        definition.

    Notes
    -----
    The crossnobis estimator (also called linear discriminant
    contrast) computes the dot product of pattern differences from
    independent halves. Because noise is independent between halves,
    the expected value of the estimator is the squared Mahalanobis
    distance of the true underlying patterns, unbiased by noise.

    Prewhitening uses the pooled noise covariance matrix (sum of
    covariances from each half) and its inverse to transform
    differences before taking the dot product. If the number of
    voxels is large relative to the number of runs, the covariance
    estimate may be ill‑conditioned and shrinkage should be applied
    (not implemented here).
    """
    n_runs, n_stimuli, n_voxels = data.shape
    # default splits: even vs odd runs
    if even_runs is None or odd_runs is None:
        even_runs = [r for r in range(n_runs) if (r % 2) == 0]
        odd_runs = [r for r in range(n_runs) if (r % 2) == 1]
    # ensure there is at least one run per half
    assert len(even_runs) > 0 and len(odd_runs) > 0, "Need at least one run in each half"

    # compute mean patterns in each half for each stimulus
    m1 = data[even_runs].mean(axis=0)  # shape (n_stimuli, n_voxels)
    m2 = data[odd_runs].mean(axis=0)

    # if prewhitening, compute pooled noise covariance
    if prewhiten:
        # subtract means per run to get residuals
        resid1 = data[even_runs] - m1[np.newaxis, ...]
        resid2 = data[odd_runs] - m2[np.newaxis, ...]
        # stack residuals
        resid = np.concatenate((resid1.reshape(len(even_runs) * n_stimuli, n_voxels),
                                resid2.reshape(len(odd_runs) * n_stimuli, n_voxels)),
                               axis=0)
        # estimate covariance; add small ridge for stability
        cov = np.cov(resid, rowvar=False) + 1e-6 * np.eye(n_voxels)
        # inverse covariance
        inv_cov = np.linalg.inv(cov)
    else:
        inv_cov = None

    # initialise RDM
    rdm = np.zeros((n_stimuli, n_stimuli), dtype=float)
    for i, j in _pairwise_indices(n_stimuli):
        diff1 = m1[i] - m1[j]
        diff2 = m2[i] - m2[j]
        if prewhiten:
            # squared crossnobis distance with prewhitening
            d = diff1.dot(inv_cov).dot(diff2)
        else:
            # no prewhitening: use simple dot product
            d = diff1.dot(diff2)
        rdm[i, j] = d
        rdm[j, i] = d
    return rdm


def rdm_from_features(features: np.ndarray, metric: str = 'correlation') -> np.ndarray:
    """Compute an RDM from feature vectors.

    Parameters
    ----------
    features : ndarray, shape (n_items, n_features)
        Feature vectors for each item. For example, activations of a
        neural network's hidden layer in response to stimuli.
    metric : {'euclidean', 'correlation', 'cosine'}, optional
        Metric used to quantify dissimilarity. Defaults to
        ``'correlation'`` (i.e. 1 − Pearson correlation). Euclidean
        distance yields squared Euclidean distance.

    Returns
    -------
    rdm : ndarray, shape (n_items, n_items)
        Symmetric matrix of pairwise dissimilarities.
    """
    from scipy.spatial.distance import pdist, squareform
    if metric == 'correlation':
        # 1 - Pearson correlation for each pair
        # pdist with 'correlation' computes 1 - Pearson correlation
        dists = pdist(features, metric)
    elif metric == 'euclidean':
        dists = pdist(features, metric)
        dists = dists ** 2  # squared distance matches crossnobis scaling
    elif metric == 'cosine':
        dists = pdist(features, metric)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    rdm = squareform(dists)
    return rdm