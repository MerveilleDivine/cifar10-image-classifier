"""Pure helpers for reproducible dataset splits."""

from __future__ import annotations

import random


def split_indices(dataset_size: int, validation_size: int, seed: int) -> tuple[list[int], list[int]]:
    """Return disjoint training and validation indices in deterministic order."""
    if dataset_size < 2:
        raise ValueError("Dataset must contain at least two samples.")
    if validation_size < 1 or validation_size >= dataset_size:
        raise ValueError("Validation size must be between 1 and dataset_size - 1.")

    indices = list(range(dataset_size))
    random.Random(seed).shuffle(indices)
    validation_indices = indices[:validation_size]
    training_indices = indices[validation_size:]
    return training_indices, validation_indices
