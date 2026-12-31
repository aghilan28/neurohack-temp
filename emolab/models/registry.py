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
from .dl_architectures import (
    DeepConvNetModel,
    EEGNetModel,
    ShallowConvNetModel,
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

    # Deep learning models (requires torch)
    reg.register(EEGNetModel.spec, EEGNetModel if EEGNetModel.spec.available else None)
    reg.register(ShallowConvNetModel.spec, ShallowConvNetModel if ShallowConvNetModel.spec.available else None)
    reg.register(DeepConvNetModel.spec, DeepConvNetModel if DeepConvNetModel.spec.available else None)
    reg.register(
        ModelSpec(
            model_id="L7_TSCEPTION",
            family="deep_learning",
            required_representation="tensor",
            supports_proba=True,
            required_packages=("torch",),
            available=False,
            description="TSception (deferred: requires explicit hemisphere montage specification)",
        ),
        factory=None,
    )
    return reg
