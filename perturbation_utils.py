"""
Stimulus perturbation utilities.

This module provides simple image manipulation functions that can be
used to test the robustness of models and the correspondence between
brain and model representations. By systematically degrading or
transforming input stimuli, we can observe how neural representations
and model features change, providing insight into the invariances
captured by each system.

Two perturbations are implemented:

1. **Occlusion**: Randomly occludes one or more square patches in
   an image by setting their pixel values to zero. This tests
   sensitivity to local information.

2. **Phase scrambling**: Randomises the phase spectrum of an image
   while preserving its amplitude spectrum. This preserves low‑level
   statistics (e.g. power spectrum) but destroys recognisable
   structure, probing mid‑level feature reliance. This function uses
   the Fourier transform and requires SciPy.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, List, Optional

from scipy.fft import fft2, ifft2


def occlude_image(
    img: np.ndarray,
    patch_size: int = 16,
    n_patches: int = 1,
    random_state: Optional[int] = None
) -> np.ndarray:
    """Randomly occlude square patches in an image.

    Parameters
    ----------
    img : ndarray, shape (H, W[, C])
        Input image. Can be 2D (grayscale) or 3D (colour). Pixel
        intensities should be in the range [0, 1].
    patch_size : int, optional
        Side length of the square patch to occlude. Defaults to 16.
    n_patches : int, optional
        Number of patches to occlude. Defaults to 1.
    random_state : int or None, optional
        Seed for reproducibility. If ``None`` (default), a new seed is
        used each call.

    Returns
    -------
    ndarray
        Image with occlusion patches applied. The original image is
        not modified.
    """
    rng = np.random.default_rng(random_state)
    out = img.copy()
    h, w = out.shape[:2]
    for _ in range(n_patches):
        top = rng.integers(0, max(1, h - patch_size + 1))
        left = rng.integers(0, max(1, w - patch_size + 1))
        out[top:top + patch_size, left:left + patch_size] = 0.0
    return out


def phase_scramble(img: np.ndarray, random_state: Optional[int] = None) -> np.ndarray:
    """Scramble the phase of an image while preserving its amplitude spectrum.

    Parameters
    ----------
    img : ndarray, shape (H, W)
        Grayscale image. Pixel intensities should be in the range [0, 1].
    random_state : int or None, optional
        Seed for reproducibility. If ``None`` (default), a new seed is
        used each call.

    Returns
    -------
    ndarray
        Phase‑scrambled image. Values are rescaled to [0, 1].

    Notes
    -----
    Phase scrambling is a common manipulation in vision research
    whereby the Fourier phase spectrum of an image is randomised
    uniformly while the amplitude spectrum is preserved. This
    disrupts recognisable structure (edges, contours) while retaining
    global frequency content. See e.g. Portilla & Simoncelli (2000).
    """
    rng = np.random.default_rng(random_state)
    # compute Fourier transform
    F = fft2(img)
    amplitude = np.abs(F)
    phase = np.angle(F)
    # generate random phase
    random_phase = rng.uniform(-np.pi, np.pi, size=img.shape)
    # combine amplitude with random phase
    scrambled = amplitude * np.exp(1j * random_phase)
    # inverse transform
    scrambled_img = np.real(ifft2(scrambled))
    # rescale to 0‑1
    scrambled_img = scrambled_img - scrambled_img.min()
    scrambled_img = scrambled_img / (scrambled_img.ptp() + 1e-12)
    return scrambled_img