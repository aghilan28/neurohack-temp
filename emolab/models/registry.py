"""Default ModelRegistry populating classical, Riemannian, and optional models."""

from __future__ import annotations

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
from .riemannian import RiemannianMDMModel, RiemannianTangentSpaceModel, TangentSpaceFusionModel
from .xgboost_model import XGBOOST_AVAILABLE, XGBoostModel


def create_default_model_registry() -> ModelRegistry:
    reg = ModelRegistry()
    reg.register(MajorityBaselineModel.spec, MajorityBaselineModel)
    reg.register(LogisticRegressionModel.spec, LogisticRegressionModel)
    reg.register(ShrinkageLDAModel.spec, ShrinkageLDAModel)
    reg.register(SVMModel.spec, SVMModel)
    reg.register(RiemannianMDMModel.spec, RiemannianMDMModel)
    reg.register(RiemannianTangentSpaceModel.spec, RiemannianTangentSpaceModel)
    reg.register(TangentSpaceFusionModel.spec, TangentSpaceFusionModel)

    # Optional boosting: honest availability invariant (available == (factory is not None))
    reg.register(XGBoostModel.spec, XGBoostModel if XGBOOST_AVAILABLE else None)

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
