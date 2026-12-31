"""Label specification contract without silent binarization or taxonomy assumptions."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from .exceptions import LabelSpecError


class TaskType(str, Enum):
    BINARY_CLASSIFICATION = "binary_classification"
    MULTICLASS_CLASSIFICATION = "multiclass_classification"
    CONTINUOUS_REGRESSION = "continuous_regression"
    ORDINAL = "ordinal"


class MissingLabelPolicy(str, Enum):
    ERROR = "error"
    DROP = "drop"
    MASK = "mask"


class LabelSpec(BaseModel):
    """Canonical label mapping and target contract."""

    model_config = ConfigDict(frozen=True)

    target_name: str
    description: str = ""
    task_type: TaskType
    original_values: tuple[Any, ...] = ()
    canonical_mapping: dict[str, int] = {}
    class_names: tuple[str, ...] = ()
    class_ids: tuple[int, ...] = ()
    label_source: str = ""
    granularity: str = "trial"
    missing_policy: MissingLabelPolicy = MissingLabelPolicy.ERROR
    mapping_provenance: str = ""
    transform_params: dict[str, Any] = {}
    unknown_values: tuple[Any, ...] = ()

    @model_validator(mode="after")
    def _validate_mapping(self) -> "LabelSpec":
        if not self.target_name.strip():
            raise LabelSpecError("target_name must be non-empty")

        if self.task_type in (TaskType.BINARY_CLASSIFICATION, TaskType.MULTICLASS_CLASSIFICATION):
            if len(self.class_names) != len(self.class_ids):
                raise LabelSpecError("class_names and class_ids must have identical length")
            if len(set(self.class_names)) != len(self.class_names):
                raise LabelSpecError("class_names must be unique")
            if len(set(self.class_ids)) != len(self.class_ids):
                raise LabelSpecError("class_ids must be unique")
            valid_ids = set(self.class_ids)
            for raw_k, mapped_id in self.canonical_mapping.items():
                if mapped_id not in valid_ids:
                    raise LabelSpecError(
                        f"canonical_mapping[{raw_k!r}]={mapped_id} not in class_ids {sorted(valid_ids)}"
                    )
            if self.task_type == TaskType.BINARY_CLASSIFICATION and self.class_ids and len(self.class_ids) != 2:
                raise LabelSpecError("binary_classification requires exactly 2 classes")

        elif self.task_type == TaskType.CONTINUOUS_REGRESSION:
            if (self.class_names or self.class_ids) and not self.transform_params:
                raise LabelSpecError(
                    "Continuous ratings cannot be silently binarized/discretized without explicit transform_params"
                )
        return self

    @property
    def has_unknown_labels(self) -> bool:
        return len(self.unknown_values) > 0
