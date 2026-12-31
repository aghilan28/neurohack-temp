"""Adaptive model eligibility engine and selection policy (Phase 8)."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict

from emolab.contracts import EEGDataset, RepresentationType

from .base import ModelRegistry
from .registry import create_default_model_registry


class ModelEligibilityStatus(str, Enum):
    ELIGIBLE = "eligible"
    CONDITIONALLY_ELIGIBLE = "conditionally_eligible"
    INELIGIBLE = "ineligible"
    UNAVAILABLE_DEPENDENCY = "unavailable_dependency"
    DEFERRED = "deferred"


class ModelEligibilityResult(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    family: str
    required_representation: str
    status: ModelEligibilityStatus
    reason: str
    conditions: tuple[str, ...] = ()


class EligibilityReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    dataset_id: str
    representation_type: RepresentationType
    n_samples: int
    results: tuple[ModelEligibilityResult, ...]

    @property
    def eligible_model_ids(self) -> tuple[str, ...]:
        return tuple(
            r.model_id for r in self.results
            if r.status in {ModelEligibilityStatus.ELIGIBLE, ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE}
        )


def evaluate_model_eligibility(
    dataset: EEGDataset,
    *,
    registry: Optional[ModelRegistry] = None,
    has_tabular_features: Optional[bool] = None,
    has_covariance: Optional[bool] = None,
    has_tensor: Optional[bool] = None,
    min_samples_for_dl: int = 8,
) -> EligibilityReport:
    """Evaluate every registered model against verified dataset representation and dependencies."""
    reg = registry or create_default_model_registry()
    rep = dataset.representation_type
    n_samples = int(dataset.data.shape[0]) if rep != RepresentationType.CONTINUOUS_EEG else 1

    tab_ok = has_tabular_features if has_tabular_features is not None else (rep == RepresentationType.PRE_EXTRACTED_FEATURES)
    cov_ok = has_covariance if has_covariance is not None else False
    ten_ok = has_tensor if has_tensor is not None else (rep in {RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG})

    results: list[ModelEligibilityResult] = []
    for mid in reg.list_models():
        spec = reg.get_spec(mid)

        if mid == "L7_TSCEPTION":
            results.append(ModelEligibilityResult(
                model_id=mid,
                family=spec.family,
                required_representation=spec.required_representation,
                status=ModelEligibilityStatus.DEFERRED,
                reason="TSception deferred: requires explicit asymmetric hemisphere montage specification",
            ))
            continue

        if not spec.available:
            results.append(ModelEligibilityResult(
                model_id=mid,
                family=spec.family,
                required_representation=spec.required_representation,
                status=ModelEligibilityStatus.UNAVAILABLE_DEPENDENCY,
                reason=f"Missing required dependency: {list(spec.required_packages)}",
            ))
            continue

        if spec.required_representation == "tabular":
            if tab_ok:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="tabular",
                    status=ModelEligibilityStatus.ELIGIBLE,
                    reason="Tabular feature representation available",
                ))
            elif rep in {RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG}:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="tabular",
                    status=ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE,
                    reason="Requires Phase 5 tabular feature extraction first",
                    conditions=("Extract tabular features via FeatureEngine.extract_tabular()",),
                ))
            else:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="tabular",
                    status=ModelEligibilityStatus.INELIGIBLE,
                    reason=f"Incompatible with {rep.value}",
                ))

        elif spec.required_representation == "covariance":
            if cov_ok:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="covariance",
                    status=ModelEligibilityStatus.ELIGIBLE,
                    reason="SPD covariance representation available",
                ))
            elif rep in {RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG}:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="covariance",
                    status=ModelEligibilityStatus.CONDITIONALLY_ELIGIBLE,
                    reason="Requires Phase 5 SPD covariance extraction first",
                    conditions=("Extract SPD covariances via FeatureEngine.extract_covariance()",),
                ))
            else:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="covariance",
                    status=ModelEligibilityStatus.INELIGIBLE,
                    reason="pre_extracted_features cannot be converted into SPD channel covariance",
                ))

        elif spec.required_representation == "tensor":
            if rep == RepresentationType.PRE_EXTRACTED_FEATURES:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="tensor",
                    status=ModelEligibilityStatus.INELIGIBLE,
                    reason="pre_extracted_features lack temporal/channel structure for raw-EEG CNNs",
                ))
            elif not ten_ok:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="tensor",
                    status=ModelEligibilityStatus.INELIGIBLE,
                    reason="Raw EEG tensor not available",
                ))
            elif n_samples < min_samples_for_dl:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="tensor",
                    status=ModelEligibilityStatus.INELIGIBLE,
                    reason=f"Insufficient samples ({n_samples} < {min_samples_for_dl}) for deep learning",
                ))
            else:
                results.append(ModelEligibilityResult(
                    model_id=mid,
                    family=spec.family,
                    required_representation="tensor",
                    status=ModelEligibilityStatus.ELIGIBLE,
                    reason="Valid raw EEG tensor and sufficient samples",
                ))

    return EligibilityReport(
        dataset_id=dataset.identity.dataset_id,
        representation_type=rep,
        n_samples=n_samples,
        results=tuple(results),
    )
