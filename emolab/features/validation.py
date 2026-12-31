"""Feature validation layer for extracted and pre-extracted feature matrices."""

from __future__ import annotations

import warnings as _warnings

import numpy as np

from emolab.contracts import EEGDataset, RepresentationType

from .base import FeatureValidationResult, FeatureValidationStatus


def validate_feature_dataset(dataset: EEGDataset) -> FeatureValidationResult:
    """Validate a ``PRE_EXTRACTED_FEATURES`` ``EEGDataset`` without modifying it."""
    if dataset.representation_type != RepresentationType.PRE_EXTRACTED_FEATURES:
        return FeatureValidationResult(
            status=FeatureValidationStatus.NOT_APPLICABLE,
            checks={"representation": "NOT_APPLICABLE"},
            warnings=("validate_feature_dataset applies only to pre_extracted_features",),
            usable=False,
        )

    arr = dataset.data
    checks: dict[str, str] = {}
    warnings: list[str] = []
    errors: list[str] = []

    if arr.ndim != 2 or arr.size == 0:
        errors.append(f"Expected non-empty 2D feature matrix, got shape {arr.shape}")
        checks["shape"] = "FAIL"
    else:
        checks["shape"] = "PASS"

    if dataset.feature_names:
        if len(dataset.feature_names) != arr.shape[1]:
            errors.append(f"feature_names count ({len(dataset.feature_names)}) != columns ({arr.shape[1]})")
            checks["feature_names"] = "FAIL"
        elif len(set(dataset.feature_names)) != len(dataset.feature_names):
            errors.append("Duplicate feature_names detected")
            checks["feature_names"] = "FAIL"
        else:
            checks["feature_names"] = "PASS"
    else:
        warnings.append("feature_names not provided")
        checks["feature_names"] = "WARNING"

    nonfinite = int((~np.isfinite(arr)).sum())
    if nonfinite > 0:
        warnings.append(f"Found {nonfinite} non-finite feature values (must be imputed fold-locally in Phase 6+)")
        checks["finite"] = "WARNING"
    else:
        checks["finite"] = "PASS"

    if nonfinite:
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore", RuntimeWarning)
            col_stds = np.nanstd(arr, axis=0)
    else:
        col_stds = np.std(arr, axis=0)
    const_count = int((col_stds <= 1e-12).sum())
    if const_count > 0:
        warnings.append(f"Found {const_count} constant feature column(s)")
        checks["constant_features"] = "WARNING"
    else:
        checks["constant_features"] = "PASS"

    status = (
        FeatureValidationStatus.FAIL
        if errors
        else (FeatureValidationStatus.WARNING if warnings else FeatureValidationStatus.PASS)
    )
    return FeatureValidationResult(
        status=status,
        checks=checks,
        warnings=tuple(warnings),
        errors=tuple(errors),
        usable=len(errors) == 0,
    )
