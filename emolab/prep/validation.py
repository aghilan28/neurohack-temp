"""Signal and metadata validation for Phase 4 preprocessing."""

from __future__ import annotations

import numpy as np

from emolab.contracts import EEGDataset, FieldState, RepresentationType

from .exceptions import SignalValidationError


def validate_for_preprocessing(dataset: EEGDataset) -> None:
    """Validate numerical and metadata invariants before preprocessing."""
    arr = dataset.data
    if arr.size == 0 or any(d <= 0 for d in arr.shape):
        raise SignalValidationError(f"Empty array shape {arr.shape} cannot be preprocessed")

    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise SignalValidationError(f"Non-numeric dtype {arr.dtype} cannot be preprocessed")

    if dataset.representation_type in (RepresentationType.CONTINUOUS_EEG, RepresentationType.EPOCHED_EEG):
        if dataset.sampling_frequency.state in {FieldState.INVALID}:
            raise SignalValidationError("sampling_frequency is marked INVALID")
        if dataset.sampling_frequency.value is not None and (
            not np.isfinite(dataset.sampling_frequency.value) or dataset.sampling_frequency.value <= 0
        ):
            raise SignalValidationError(
                f"Invalid sampling_frequency={dataset.sampling_frequency.value!r}"
            )
