"""
Utilities for splitting stimulus indices into train, validation, and test
partitions.  A stimulus-level split ensures that each item appears in
exactly one partition so that model evaluation measures true
generalisation to new stimuli rather than memorising idiosyncratic
patterns of individual items.

This module is self‑contained and does not rely on the presence of
fMRI data. It simply returns lists of integer indices representing the
stimuli. When the real dataset is available, the user can map these
indices to actual stimulus names or entries in the data structure.

Example
-------
>>> from neuro_project.data_split import split_stimuli
>>> partitions = split_stimuli(n_stimuli=10, train_ratio=0.6, val_ratio=0.2, random_state=42)
>>> sorted(partitions['train'] + partitions['val'] + partitions['test'])
list(range(10))
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List

def split_stimuli(
    n_stimuli: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    random_state: int | None = None
) -> Dict[str, List[int]]:
    """Split stimulus indices into train/validation/test sets.

    Parameters
    ----------
    n_stimuli : int
        Total number of unique stimuli in the experiment.
    train_ratio : float, optional
        Proportion of stimuli allocated to the training set. Must be between
        0 and 1. Defaults to 0.6.
    val_ratio : float, optional
        Proportion of stimuli allocated to the validation set. Defaults to 0.2.
        The remainder goes to the test set.
    random_state : int or None, optional
        Seed for the random number generator to ensure reproducibility. If
        ``None`` (default) the split will be random each call.

    Returns
    -------
    dict
        Dictionary with keys ``'train'``, ``'val'`` and ``'test'`` mapping
        to lists of stimulus indices.

    Notes
    -----
    - The function uses a simple random shuffle followed by slicing at
      the specified ratios. If you need more sophisticated splitting
      strategies (e.g. stratified by category), modify or extend this
      function accordingly.
    - The returned indices are zero‑based. When used with data arrays
      indexed along the stimulus dimension, they should align directly.
    """
    assert 0 < train_ratio < 1, "train_ratio must be between 0 and 1"
    assert 0 <= val_ratio < 1, "val_ratio must be between 0 and 1"
    assert train_ratio + val_ratio < 1, "train_ratio + val_ratio must be less than 1"

    rng = np.random.default_rng(random_state)
    indices = np.arange(n_stimuli)
    rng.shuffle(indices)

    n_train = int(round(train_ratio * n_stimuli))
    n_val = int(round(val_ratio * n_stimuli))

    train_indices = indices[:n_train].tolist()
    val_indices = indices[n_train:n_train + n_val].tolist()
    test_indices = indices[n_train + n_val:].tolist()

    return {
        'train': train_indices,
        'val': val_indices,
        'test': test_indices
    }