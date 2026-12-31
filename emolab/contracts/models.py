"""Model input compatibility contract for Phase 7 & Phase 8."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, model_validator

from .dataset import RepresentationType
from .exceptions import ContractValidationError


class ModelInputSpec(BaseModel):
    """Declares what data representation, shape, channels, and labels a model requires."""

    model_config = ConfigDict(frozen=True, protected_namespaces=())

    model_id: str
    supported_representations: tuple[RepresentationType, ...]
    expected_ndim: int
    required_axes: tuple[str, ...]
    min_channels: Optional[int] = None
    required_channels: tuple[str, ...] = ()
    required_feature_names: tuple[str, ...] = ()
    expected_dtype: str = "float64"
    requires_labels: bool = True
    min_classes: int = 2

    @model_validator(mode="after")
    def _validate_spec(self) -> "ModelInputSpec":
        if not self.model_id.strip():
            raise ContractValidationError("model_id", "must be non-empty")
        if not self.supported_representations:
            raise ContractValidationError("supported_representations", "must be non-empty")
        if self.expected_ndim != len(self.required_axes):
            raise ContractValidationError(
                "required_axes",
                f"length ({len(self.required_axes)}) must match expected_ndim ({self.expected_ndim})",
            )
        if self.min_classes < 2 and self.requires_labels:
            raise ContractValidationError("min_classes", "must be >= 2 when requires_labels=True")
        return self
