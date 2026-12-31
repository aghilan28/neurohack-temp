"""Deep-learning training contracts, tensor validation, and PyTorch availability check."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .exceptions import ModelValidationError

TORCH_AVAILABLE: bool = find_spec("torch") is not None


class DLTrainingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    epochs: int = Field(default=30, ge=1)
    batch_size: int = Field(default=16, ge=1)
    optimizer: str = "adamw"  # adamw | adam | sgd
    learning_rate: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    seed: int = Field(default=42, ge=0)
    device: str = "cpu"  # cpu | cuda | auto
    early_stopping_patience: int = Field(default=5, ge=1)
    lr_scheduler: Optional[str] = "cosine"  # None | cosine | step
    val_fraction: float = Field(default=0.2, gt=0.0, lt=0.5)
    checkpoint_dir: Optional[Path] = None


class DLTrainingResult(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    train_loss_history: tuple[float, ...]
    val_loss_history: tuple[float, ...] = ()
    best_epoch: int
    stopping_reason: str
    duration_seconds: float
    device: str
    seed: int
    checkpoint_path: Optional[str] = None
    fit_ledger_entries: int = 0


def validate_dl_tensor_and_labels(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    *,
    expected_channels: Optional[int] = None,
    expected_timepoints: Optional[int] = None,
    min_classes: int = 2,
) -> tuple[int, int, int]:
    """Validate 3D/4D EEG tensor ``(N, C, T)`` or ``(N, C, T, 1)`` and optional labels.

    Returns ``(n_samples, n_channels, n_timepoints)``.
    """
    if not isinstance(X, np.ndarray) or X.ndim not in (3, 4):
        raise ModelValidationError(
            f"Deep-learning EEG models require 3D (N, C, T) or 4D (N, C, T, 1) tensor, got shape {getattr(X, 'shape', None)}"
        )
    if X.ndim == 4 and X.shape[3] != 1:
        raise ModelValidationError(f"4D tensor last dimension must be 1, got {X.shape}")
    if any(d <= 0 for d in X.shape):
        raise ModelValidationError(f"Tensor cannot have empty dimensions: {X.shape}")
    if not (np.issubdtype(X.dtype, np.floating) or np.issubdtype(X.dtype, np.integer)):
        raise ModelValidationError(f"Tensor dtype must be numeric, got {X.dtype}")
    if not np.isfinite(X).all():
        raise ModelValidationError("Tensor contains NaN or Inf values")

    n_samp, n_ch, n_t = int(X.shape[0]), int(X.shape[1]), int(X.shape[2])
    if expected_channels is not None and n_ch != expected_channels:
        raise ModelValidationError(f"Expected {expected_channels} channels, got {n_ch}")
    if expected_timepoints is not None and n_t != expected_timepoints:
        raise ModelValidationError(f"Expected {expected_timepoints} timepoints, got {n_t}")

    if y is not None:
        if len(y) != n_samp:
            raise ModelValidationError(f"Tensor samples ({n_samp}) != len(y) ({len(y)})")
        if np.unique(y).size < min_classes:
            raise ModelValidationError(f"Requires >= {min_classes} classes, found {np.unique(y).size}")

    return n_samp, n_ch, n_t
