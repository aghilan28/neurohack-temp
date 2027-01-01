"""Public API for Phase 7 Classical ML & Riemannian Models."""

from __future__ import annotations

from .artifacts import (
    ARTIFACT_VERSION_V2,
    ModelArtifactMetadata,
    load_model_artifact,
    read_artifact_sidecar,
    save_model_artifact,
)
from .base import BaseEmotionModel, ModelRegistry, ModelSpec
from .classical import (
    LogisticRegressionModel,
    MajorityBaselineModel,
    SVMModel,
    ShrinkageLDAModel,
)
from .dl_architectures import (
    DeepConvNetModel,
    EEGNetModel,
    ShallowConvNetModel,
)
from .dl_contracts import (
    TORCH_AVAILABLE,
    DLTrainingConfig,
    DLTrainingResult,
    validate_dl_tensor_and_labels,
)
from .dl_trainer import PyTorchTrainer, load_dl_checkpoint
from .eligibility import (
    EligibilityReport,
    ModelEligibilityResult,
    ModelEligibilityStatus,
    evaluate_model_eligibility,
)
from .exceptions import (
    ArtifactSecurityError,
    ModelCompatibilityError,
    ModelError,
    ModelNotFittedError,
    ModelUnavailableError,
    ModelValidationError,
    RiemannianNumericalError,
    TrainingBudgetExceeded,
    TrainingError,
)
from .pipeline import FoldPredictionResult, FoldTrainingConfig, FoldTrainingPipeline
from .registry import create_default_model_registry
from .riemannian import (
    RiemannianMDMModel,
    RiemannianTangentSpaceModel,
    TangentSpaceFusionModel,
    validate_spd_batch,
)
from .selection import ModelSelectionResult, select_best_model_nested
from .xgboost_model import XGBOOST_AVAILABLE, XGBoostModel

__all__ = [
    "ARTIFACT_VERSION_V2",
    "ArtifactSecurityError",
    "BaseEmotionModel",
    "DLTrainingConfig",
    "DLTrainingResult",
    "DeepConvNetModel",
    "EEGNetModel",
    "EligibilityReport",
    "FoldPredictionResult",
    "FoldTrainingConfig",
    "FoldTrainingPipeline",
    "LogisticRegressionModel",
    "MajorityBaselineModel",
    "ModelArtifactMetadata",
    "ModelCompatibilityError",
    "ModelEligibilityResult",
    "ModelEligibilityStatus",
    "ModelError",
    "ModelNotFittedError",
    "ModelRegistry",
    "ModelSelectionResult",
    "ModelSpec",
    "ModelUnavailableError",
    "ModelValidationError",
    "PyTorchTrainer",
    "RiemannianMDMModel",
    "RiemannianNumericalError",
    "RiemannianTangentSpaceModel",
    "SVMModel",
    "ShallowConvNetModel",
    "ShrinkageLDAModel",
    "TORCH_AVAILABLE",
    "TangentSpaceFusionModel",
    "TrainingBudgetExceeded",
    "TrainingError",
    "XGBOOST_AVAILABLE",
    "XGBoostModel",
    "create_default_model_registry",
    "evaluate_model_eligibility",
    "load_dl_checkpoint",
    "load_model_artifact",
    "read_artifact_sidecar",
    "save_model_artifact",
    "select_best_model_nested",
    "validate_dl_tensor_and_labels",
    "validate_spd_batch",
]
