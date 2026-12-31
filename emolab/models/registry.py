"""Default ModelRegistry populating classical, Riemannian, and optional models."""

from __future__ import annotations

from importlib.util import find_spec

from .base import ModelRegistry, ModelSpec
from .classical import (
    LogisticRegressionModel,
    MajorityBaselineModel,
    SVMModel,
    ShrinkageLDAModel,
)
from .riemannian import RiemannianMDMModel, RiemannianTangentSpaceModel


def create_default_model_registry() -> ModelRegistry:
    reg = ModelRegistry()
    reg.register(MajorityBaselineModel.spec, MajorityBaselineModel)
    reg.register(LogisticRegressionModel.spec, LogisticRegressionModel)
    reg.register(ShrinkageLDAModel.spec, ShrinkageLDAModel)
    reg.register(SVMModel.spec, SVMModel)
    reg.register(RiemannianMDMModel.spec, RiemannianMDMModel)
    reg.register(RiemannianTangentSpaceModel.spec, RiemannianTangentSpaceModel)

    # Optional boosting: only available if xgboost is actually installed
    xgb_available = find_spec("xgboost") is not None
    reg.register(
        ModelSpec(
            model_id="L5_XGB",
            family="boosting",
            required_representation="tabular",
            supports_proba=True,
            required_packages=("xgboost",),
            available=xgb_available,
            description="XGBoost classifier (optional; deferred when xgboost not installed)",
        ),
        factory=None,
    )
    return reg
