"""
main
====

This script demonstrates the end‑to‑end pipeline for computing
representational similarity analysis (RSA) and voxelwise encoding metrics
without requiring any external fMRI dataset.  Instead, we simulate
synthetic stimuli, generate simple spike‑based features via a LIF spiking
network, synthesise fMRI responses with a random linear transform, and
then compute cross‑validated RDMs, RSA correlations and encoding fits.

To run the demonstration, execute::

    python -m neuro_project.main

The printed output summarises the mean cross‑validated encoding R^2
across voxels and the RSA Spearman correlation between the synthetic
fMRI representational geometry and the SNN feature geometry.  These
numbers are not meaningful in absolute terms, but they illustrate how
the utilities in this repository can be combined.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple

from neuro_project.sn_model import SimpleSNN
from neuro_project.rdm_utils import crossnobis_rdm, rdm_from_features
from neuro_project.rsa_utils import rdm_correlation
from neuro_project.encoding_utils import ridge_encoding


def simulate_data(
    n_stimuli: int,
    input_dim: int,
    n_voxels: int,
    noise_scale: float = 0.1,
    seed: int = 42,
    n_runs: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate input features and fMRI responses for demonstration.

    Args:
        n_stimuli: Number of experimental conditions (stimuli).
        input_dim: Dimensionality of the synthetic feature vectors.
        n_voxels: Number of voxels in the simulated fMRI responses.
        noise_scale: Standard deviation of Gaussian noise added to fMRI signals.
        seed: Random seed for reproducibility.

    Returns:
        A triple (X, snn_features, fmri_data) where ``X`` is the
        matrix of raw input features (shape [n_stimuli, input_dim]),
        ``snn_features`` are the spiking network features (shape [n_stimuli,
        n_neurons]) and ``fmri_data`` is an array of shape
        [n_runs, n_stimuli, n_voxels] containing ``n_runs`` independent
        runs of fMRI responses.
    """
    rng = np.random.default_rng(seed)
    # Random input feature vectors
    X = rng.normal(size=(n_stimuli, input_dim)).astype(np.float32)
    # Initialise a simple SNN and extract spike‑count features
    snn = SimpleSNN(input_dim=input_dim, n_neurons=15, n_steps=20, seed=seed)
    snn_features = snn.extract_features(X)
    # Generate a random weight matrix mapping input to voxels
    W_true = rng.normal(scale=1.0, size=(input_dim, n_voxels)).astype(np.float32)
    fmri_data = np.zeros((n_runs, n_stimuli, n_voxels), dtype=np.float32)
    for r in range(n_runs):
        noise = rng.normal(scale=noise_scale, size=(n_stimuli, n_voxels)).astype(np.float32)
        fmri_data[r] = X @ W_true + noise
    return X, snn_features, fmri_data


def compute_rsa_and_encoding(
    snn_features: np.ndarray,
    fmri_data: np.ndarray,
    ridge_alpha: float = 1.0,
) -> Tuple[float, float]:
    """Compute RSA and encoding metrics for synthetic data.

    Args:
        snn_features: Spike‑count features for each stimulus (shape
            [n_stimuli, n_neurons]).
        fmri_data: Simulated fMRI responses with shape
            [2, n_stimuli, n_voxels].  The first axis corresponds to two
            independent replicates (e.g., runs).  Crossnobis distances will
            be computed between these halves.
        ridge_alpha: Regularisation strength for ridge regression when
            computing encoding fits.

    Returns:
        A tuple (mean_r2, rsa_correlation) where ``mean_r2`` is the average
        R^2 across voxels from ridge encoding and ``rsa_correlation`` is the
        Spearman correlation between the crossnobis RDM of the fMRI data
        and the correlation RDM of the SNN features.
    """
    # Compute an fMRI RDM. Although cross‑validated distances are ideal,
    # they can be unstable with small numbers of runs and simplistic
    # simulations.  We therefore take the mean response across runs and
    # compute a correlation‑distance RDM, which captures how stimulus
    # patterns differ in the mean activation space.  In a real study you
    # might use crossnobis_rdm instead (see rdm_utils).  To compare
    # approaches, you could uncomment the crossnobis call below.

    # rdm_fmri = crossnobis_rdm(fmri_data, prewhiten=False)
    mean_fmri = np.mean(fmri_data, axis=0)  # shape (n_stimuli, n_voxels)
    rdm_fmri = rdm_from_features(mean_fmri, metric="correlation")

    # Compute RDM for SNN features.  When deriving a dissimilarity matrix
    # from spiking features it is important to choose a metric that
    # handles constant activation patterns gracefully.  Using the
    # correlation metric directly can produce NaNs if any stimulus
    # elicits a constant firing rate across all neurons.  The Euclidean
    # distance avoids this problem and produces finite dissimilarities
    # even for constant patterns.  See `rdm_utils.rdm_from_features` for
    # details.
    rdm_snn = rdm_from_features(snn_features, metric="euclidean")
    # Compute Spearman correlation between the two RDMs.  `rdm_correlation`
    # returns only the correlation coefficient (unlike `permutation_test`
    # which also returns a p‑value).
    rsa_corr = rdm_correlation(rdm_fmri, rdm_snn, method="spearman")
    # Fit encoding model from SNN features to mean fMRI responses across runs
    mean_fmri = fmri_data.mean(axis=0)
    enc_result = ridge_encoding(snn_features, mean_fmri, alpha=ridge_alpha)
    # The EncodingResult already contains mean_r2, so we access it directly.
    return float(enc_result.mean_r2), float(rsa_corr)


def main() -> None:
    """Run a synthetic demonstration of RSA and encoding analyses."""
    # Simulate data
    X, snn_features, fmri_data = simulate_data(n_stimuli=30, input_dim=10, n_voxels=20)
    mean_r2, rsa_corr = compute_rsa_and_encoding(snn_features, fmri_data)
    print(f"Mean ridge encoding R^2 across voxels: {mean_r2:.3f}")
    print(f"Spearman correlation between fMRI and SNN RDMs: {rsa_corr:.3f}")


if __name__ == "__main__":
    main()
