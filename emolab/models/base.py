"""Shared model interface, ModelSpec, and ModelRegistry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from .exceptions import (
    ModelCompatibilityError,
    ModelNotFittedError,
    ModelUnavailableError,
    ModelValidationError,
)


class ModelSpec(BaseModel):
    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    family: str  # "baseline" | "classical" | "riemannian" | "deep_learning"
    required_representation: str  # "tabular" | "covariance" | "tensor"
    supports_proba: bool = True
    required_packages: tuple[str, ...] = ("scikit-learn",)
    available: bool = True
    hyperparams: dict[str, Any] = {}
    description: str = ""


class BaseEmotionModel(ABC):
    """Uniform interface for classical and Riemannian emotion classifiers."""

    spec: ModelSpec

    def __init__(self, **params: Any) -> None:
        self._params = dict(params)
        self._fitted = False
        self._classes: Optional[np.ndarray] = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def classes_(self) -> np.ndarray:
        if not self._fitted or self._classes is None:
            raise ModelNotFittedError(f"Model {self.spec.model_id!r} is not fitted")
        return self._classes

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseEmotionModel":
        """Fit model strictly on authorized training data."""

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels for ``X``."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities when supported by the estimator."""
        raise ModelValidationError(f"Model {self.spec.model_id!r} does not support predict_proba")

    def get_metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.spec.model_id,
            "family": self.spec.family,
            "required_representation": self.spec.required_representation,
            "supports_proba": self.spec.supports_proba,
            "fitted": self._fitted,
            "params": dict(self._params),
            "classes": self._classes.tolist() if self._classes is not None else None,
        }


class ModelRegistry:
    """Central registry for classical, Riemannian, and optional models."""

    def __init__(self) -> None:
        self._specs: dict[str, ModelSpec] = {}
        self._factories: dict[str, Callable[..., BaseEmotionModel]] = {}

    def register(self, spec: ModelSpec, factory: Optional[Callable[..., BaseEmotionModel]] = None) -> None:
        if not spec.model_id:
            raise ValueError("model_id must be non-empty")
        if spec.model_id in self._specs:
            raise ValueError(f"Duplicate model registration: {spec.model_id!r}")
        self._specs[spec.model_id] = spec
        if factory is not None:
            self._factories[spec.model_id] = factory

    def get_spec(self, model_id: str) -> ModelSpec:
        if model_id not in self._specs:
            raise ModelValidationError(f"Unknown model_id: {model_id!r}")
        return self._specs[model_id]

    def create(self, model_id: str, **params: Any) -> BaseEmotionModel:
        spec = self.get_spec(model_id)
        if not spec.available or model_id not in self._factories:
            raise ModelUnavailableError(
                f"Model {model_id!r} is unavailable; missing required packages: {spec.required_packages}",
                context={"model_id": model_id, "required_packages": spec.required_packages},
            )
        try:
            return self._factories[model_id](**params)
        except TypeError as exc:
            raise ModelValidationError(
                f"Invalid parameters for model {model_id!r}: {exc}",
                context={"model_id": model_id, "params": params},
            ) from exc

    def check_compatibility(self, model_id: str, representation: str) -> None:
        spec = self.get_spec(model_id)
        if spec.required_representation != representation:
            raise ModelCompatibilityError(
                f"Model {model_id!r} requires {spec.required_representation!r}, got {representation!r}"
            )

    def list_models(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs.keys()))

    def list_available(self) -> tuple[str, ...]:
        return tuple(sorted(k for k, v in self._specs.items() if v.available))
