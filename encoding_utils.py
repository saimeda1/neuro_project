"""
Voxelwise encoding model utilities.

These functions implement simple linear encoding models that map
model features onto observed voxel responses. Given a matrix of
feature representations (n_samples × n_features) and a matrix of
voxel responses (n_samples × n_voxels), we fit ridge regression
weights and compute prediction accuracies on held‑out data. The
resulting R² scores quantify how much variance in each voxel is
explained by the model. Encoding models complement RSA by
providing a voxel‑wise assessment of correspondence between models
and brain activity.

The implementation uses scikit‑learn's ``Ridge`` estimator. It
supports splitting the data into training and testing sets or
accepting pre‑defined splits. Additionally, a simple diagonal ridge
regularisation is applied to stabilise weight estimates when
features are high‑dimensional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Optional

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score


@dataclass
class EncodingResult:
    """Stores the outcome of an encoding model fit.

    Attributes
    ----------
    r2_per_voxel : ndarray
        Vector of R² scores for each voxel. Higher values indicate better
        prediction accuracy. Values below zero occur when the model
        performs worse than simply predicting the mean.
    mean_r2 : float
        Average R² across voxels.
    weights : ndarray
        Estimated weight matrix of shape (n_features, n_voxels). Only
        returned if ``return_weights`` was ``True``.
    """
    r2_per_voxel: np.ndarray
    mean_r2: float
    weights: Optional[np.ndarray] = None


def ridge_encoding(
    features: np.ndarray,
    voxels: np.ndarray,
    alpha: float = 1.0,
    test_size: float = 0.2,
    random_state: Optional[int] = None,
    return_weights: bool = False
) -> EncodingResult:
    """Fit ridge regression to predict voxel responses from model features.

    Parameters
    ----------
    features : ndarray, shape (n_samples, n_features)
        Feature representations of stimuli extracted from a model.
    voxels : ndarray, shape (n_samples, n_voxels)
        Observed voxel responses. The number of samples must match
        ``features``.
    alpha : float, optional
        Ridge regularisation strength. Larger values shrink weights
        towards zero. Defaults to 1.0.
    test_size : float, optional
        Proportion of samples reserved for testing. Must be in the
        interval (0, 1). Defaults to 0.2.
    random_state : int or None, optional
        Seed for splitting the data into train and test sets.
    return_weights : bool, optional
        Whether to return the estimated weight matrix. Defaults to
        ``False``.

    Returns
    -------
    EncodingResult
        Object containing per‑voxel R², mean R² and optionally the
        weight matrix.
    """
    assert features.shape[0] == voxels.shape[0], "Number of samples must match"
    n_samples = features.shape[0]
    # create a random permutation for splitting
    rng = np.random.default_rng(random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    split = int(np.round((1.0 - test_size) * n_samples))
    train_idx = indices[:split]
    test_idx = indices[split:]
    X_train, X_test = features[train_idx], features[test_idx]
    Y_train, Y_test = voxels[train_idx], voxels[test_idx]
    # fit ridge model per voxel simultaneously
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)
    # compute R² for each voxel individually
    r2 = np.array([
        r2_score(Y_test[:, v], Y_pred[:, v]) for v in range(Y_test.shape[1])
    ])
    result = EncodingResult(r2_per_voxel=r2, mean_r2=float(np.nanmean(r2)))
    if return_weights:
        result.weights = model.coef_.T  # shape (n_features, n_voxels)
    return result