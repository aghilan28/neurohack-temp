"""Epistemic field-state contract for metadata certainty tracking."""

from __future__ import annotations

from enum import Enum
from typing import Any, Generic, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

T = TypeVar("T")


class FieldState(str, Enum):
    """Explicit epistemic state of a metadata field."""

    KNOWN = "known"
    DECLARED = "declared"
    INFERRED = "inferred"
    MISSING = "missing"
    UNKNOWN = "unknown"
    INVALID = "invalid"
    NOT_APPLICABLE = "not_applicable"


_VALUE_REQUIRED_STATES = {FieldState.KNOWN, FieldState.DECLARED, FieldState.INFERRED}
_VALUE_FORBIDDEN_STATES = {FieldState.MISSING, FieldState.UNKNOWN, FieldState.NOT_APPLICABLE}


class Field(BaseModel, Generic[T]):
    """Generic metadata wrapper preserving value, epistemic state, and provenance.

    Inferred values are never treated as equivalent to directly observed (`KNOWN`)
    or explicitly user-supplied (`DECLARED`) values.
    """

    model_config = ConfigDict(frozen=True)

    state: FieldState
    value: Optional[T] = None
    source: str = ""
    inference_rule: Optional[str] = None
    validation_note: Optional[str] = None
    reason: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _coerce_unparameterized_field(cls, data: Any) -> Any:
        if isinstance(data, Field):
            return data.model_dump()
        return data

    @model_validator(mode="after")
    def _validate_state_value_consistency(self) -> "Field[T]":
        if self.state in _VALUE_REQUIRED_STATES and self.value is None:
            raise ValueError(f"Field with state '{self.state.value}' must provide a non-None value.")
        if self.state in _VALUE_FORBIDDEN_STATES and self.value is not None:
            raise ValueError(f"Field with state '{self.state.value}' must have value=None.")
        if self.state == FieldState.INFERRED and not (self.inference_rule and self.inference_rule.strip()):
            raise ValueError("Field with state 'inferred' must specify a non-empty inference_rule.")
        if self.state == FieldState.INVALID and not (self.reason or self.validation_note):
            raise ValueError("Field with state 'invalid' must specify reason or validation_note.")
        return self

    @property
    def is_observed_or_declared(self) -> bool:
        """True only for directly observed (KNOWN) or explicitly supplied (DECLARED) values."""
        return self.state in {FieldState.KNOWN, FieldState.DECLARED}

    @property
    def is_blocking(self) -> bool:
        """True when the field state must block downstream training/evaluation."""
        return self.state in {FieldState.UNKNOWN, FieldState.INVALID}

    @classmethod
    def known(cls, value: T, source: str = "source") -> "Field[T]":
        return cls(state=FieldState.KNOWN, value=value, source=source)

    @classmethod
    def declared(cls, value: T, source: str = "config") -> "Field[T]":
        return cls(state=FieldState.DECLARED, value=value, source=source)

    @classmethod
    def inferred(cls, value: T, inference_rule: str, source: str = "inference") -> "Field[T]":
        return cls(state=FieldState.INFERRED, value=value, source=source, inference_rule=inference_rule)

    @classmethod
    def missing(cls, reason: str = "not provided", source: str = "") -> "Field[T]":
        return cls(state=FieldState.MISSING, value=None, source=source, reason=reason)

    @classmethod
    def unknown(cls, reason: str = "unmapped or ambiguous", source: str = "") -> "Field[T]":
        return cls(state=FieldState.UNKNOWN, value=None, source=source, reason=reason)

    @classmethod
    def not_applicable(cls, reason: str = "not applicable to representation") -> "Field[T]":
        return cls(state=FieldState.NOT_APPLICABLE, value=None, reason=reason)

    @classmethod
    def invalid(cls, reason: str, value: Optional[T] = None, source: str = "") -> "Field[T]":
        return cls(state=FieldState.INVALID, value=value, source=source, reason=reason)
