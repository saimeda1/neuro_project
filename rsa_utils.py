"""
Representational similarity analysis utilities.

This module contains functions for comparing representational
dissimilarity matrices (RDMs) and computing correlation measures
between them. RSA is widely used to compare patterns of neural
activity to patterns of model activations and behavioural measures.

We implement both Pearson and Spearman correlation as options, and
provide permutation testing and bootstrap confidence intervals.
These functions operate solely on RDMs and do not require access
to raw neuroimaging data, making them suitable for evaluating
synthetic or model‐generated RDMs as well.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Sequence
from scipy.stats import spearmanr, pearsonr


def vectorise_rdm(rdm: np.ndarray) -> np.ndarray:
    """Vectorise the upper triangular portion of an RDM.

    Parameters
    ----------
    rdm : ndarray, shape (n_items, n_items)
        Symmetric representational dissimilarity matrix.

    Returns
    -------
    vec : ndarray, shape (n_items * (n_items - 1) / 2,)
        1D vector containing the upper triangular elements of ``rdm``.

    Notes
    -----
    Diagonal elements are excluded. The order of elements follows
    the order of the indices where ``i < j``.
    """
    n = rdm.shape[0]
    assert rdm.shape == (n, n), "Input must be square"
    vec = rdm[np.triu_indices(n=n, k=1)]
    return vec


def rdm_correlation(
    rdm1: np.ndarray,
    rdm2: np.ndarray,
    method: str = 'spearman'
) -> float:
    """Compute correlation between two RDMs.

    Parameters
    ----------
    rdm1, rdm2 : ndarray, shape (n_items, n_items)
        Representational dissimilarity matrices to compare. They must
        have the same shape and correspond to the same set of items.
    method : {'spearman', 'pearson'}, optional
        Correlation measure to use. Spearman (rank) correlation is
        robust to monotonic transformations and is often preferred
        when comparing dissimilarities. Pearson assesses linear
        correspondence.

    Returns
    -------
    corr : float
        Correlation coefficient. Returns NaN if the variance of the
        vectorised RDMs is zero (e.g. constant RDM).
    """
    vec1 = vectorise_rdm(rdm1)
    vec2 = vectorise_rdm(rdm2)
    if method == 'spearman':
        corr, _ = spearmanr(vec1, vec2)
    elif method == 'pearson':
        corr, _ = pearsonr(vec1, vec2)
    else:
        raise ValueError(f"Unknown method: {method}")
    return corr


def permutation_test(
    rdm1: np.ndarray,
    rdm2: np.ndarray,
    n_permutations: int = 1000,
    method: str = 'spearman',
    random_state: int | None = None
) -> Tuple[float, float]:
    """Permutation test for relatedness of two RDMs.

    Null hypothesis: there is no systematic relationship between
    dissimilarity patterns. We randomly permute the item labels of
    ``rdm2`` and compute the correlation for each permutation. The
    p‑value is the proportion of permutations with correlation equal
    to or exceeding the observed correlation in absolute value.

    Parameters
    ----------
    rdm1, rdm2 : ndarray, shape (n_items, n_items)
        RDMs to compare.
    n_permutations : int, optional
        Number of random permutations to perform. Defaults to 1000.
    method : {'spearman', 'pearson'}, optional
        Correlation measure for RSA. Defaults to 'spearman'.
    random_state : int or None, optional
        Seed for reproducibility.

    Returns
    -------
    corr_observed : float
        Correlation between the two RDMs without permutation.
    p_value : float
        Two‑sided p‑value estimated from the permutation distribution.
    """
    rng = np.random.default_rng(random_state)
    n_items = rdm1.shape[0]
    corr_observed = rdm_correlation(rdm1, rdm2, method=method)
    # vectorise rdm1 outside the loop for speed
    vec1 = vectorise_rdm(rdm1)
    # accumulate correlations under null
    corrs = np.empty(n_permutations)
    for idx in range(n_permutations):
        perm = rng.permutation(n_items)
        perm_rdm2 = rdm2[perm][:, perm]
        vec2 = vectorise_rdm(perm_rdm2)
        if method == 'spearman':
            c, _ = spearmanr(vec1, vec2)
        else:
            c, _ = pearsonr(vec1, vec2)
        corrs[idx] = c
    # two‑sided p‑value: proportion of permuted |corr| >= |observed|
    p = np.mean(np.abs(corrs) >= np.abs(corr_observed))
    return corr_observed, p