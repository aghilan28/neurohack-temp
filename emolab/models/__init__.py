"""Public API for Phase 7 Classical ML & Riemannian Models."""

from __future__ import annotations

from .artifacts import ModelArtifactMetadata, load_model_artifact, save_model_artifact
from .base import BaseEmotionModel, ModelRegistry, ModelSpec
from .classical import (
    LogisticRegressionModel,
    MajorityBaselineModel,
    SVMModel,
    ShrinkageLDAModel,
)
from .exceptions import (
    ModelCompatibilityError,
    ModelError,
    ModelNotFittedError,
    ModelUnavailableError,
    ModelValidationError,
    RiemannianNumericalError,
    TrainingError,
)
from .pipeline import FoldPredictionResult, FoldTrainingConfig, FoldTrainingPipeline
from .registry import create_default_model_registry
from .riemannian import (
    RiemannianMDMModel,
    RiemannianTangentSpaceModel,
    validate_spd_batch,
)
from .selection import ModelSelectionResult, select_best_model_nested

__all__ = [
    "BaseEmotionModel",
    "FoldPredictionResult",
    "FoldTrainingConfig",
    "FoldTrainingPipeline",
    "LogisticRegressionModel",
    "MajorityBaselineModel",
    "ModelArtifactMetadata",
    "ModelCompatibilityError",
    "ModelError",
    "ModelNotFittedError",
    "ModelRegistry",
    "ModelSelectionResult",
    "ModelSpec",
    "ModelUnavailableError",
    "ModelValidationError",
    "RiemannianMDMModel",
    "RiemannianNumericalError",
    "RiemannianTangentSpaceModel",
    "SVMModel",
    "ShrinkageLDAModel",
    "TrainingError",
    "create_default_model_registry",
    "load_model_artifact",
    "save_model_artifact",
    "select_best_model_nested",
    "validate_spd_batch",
]
