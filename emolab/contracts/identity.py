"""Metadata identity and parent-child nesting contracts."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, model_validator

from .exceptions import MetadataIdentityError
from .field_state import Field, FieldState


class SubjectRef(BaseModel):
    model_config = ConfigDict(frozen=True)
    subject_id: Field[str]


class SessionRef(BaseModel):
    model_config = ConfigDict(frozen=True)
    session_id: Field[str]
    subject_id: Field[str]


class StimulusRef(BaseModel):
    model_config = ConfigDict(frozen=True)
    stimulus_id: Field[str]


class TrialRef(BaseModel):
    """Composite trial identity. ``trial_id`` alone is never assumed globally unique."""

    model_config = ConfigDict(frozen=True)
    trial_id: Field[str]
    subject_id: Field[str]
    session_id: Field[str]
    stimulus_id: Field[str] = Field.not_applicable("stimulus_id not supplied")

    @property
    def composite_key(self) -> tuple[Optional[str], Optional[str], Optional[str]]:
        return (self.subject_id.value, self.session_id.value, self.trial_id.value)


class WindowRef(BaseModel):
    """Window identity with explicit parent trial/recording link."""

    model_config = ConfigDict(frozen=True)
    window_id: str
    parent_trial_key: Optional[tuple[Optional[str], Optional[str], Optional[str]]] = None
    parent_recording_id: Optional[str] = None
    start_sample: int
    end_sample: int

    @model_validator(mode="after")
    def _validate_bounds_and_parent(self) -> "WindowRef":
        if not self.window_id.strip():
            raise ValueError("window_id must be non-empty")
        if self.end_sample <= self.start_sample or self.start_sample < 0:
            raise ValueError(f"Invalid window sample bounds: [{self.start_sample}, {self.end_sample})")
        if self.parent_trial_key is None and not self.parent_recording_id:
            raise ValueError("WindowRef must reference either parent_trial_key or parent_recording_id")
        return self


class SampleRef(BaseModel):
    """Sample/epoch/feature-row identity preserving optional parent trial link."""

    model_config = ConfigDict(frozen=True)
    sample_id: str
    subject_id: Field[str]
    session_id: Field[str]
    trial_id: Field[str]
    stimulus_id: Field[str] = Field.not_applicable("stimulus_id not supplied")
    window_id: Field[str] = Field.not_applicable("window_id not supplied")
    group_id: Field[str] = Field.not_applicable("group_id not supplied")

    @property
    def composite_trial_key(self) -> Optional[tuple[Optional[str], Optional[str], Optional[str]]]:
        if self.trial_id.value is None:
            return None
        return (self.subject_id.value, self.session_id.value, self.trial_id.value)


def validate_identity_hierarchy(
    samples: tuple[SampleRef, ...],
    trials: tuple[TrialRef, ...] = (),
    windows: tuple[WindowRef, ...] = (),
) -> None:
    """Validate uniqueness, composite nesting, and parent-child consistency.

    Raises ``MetadataIdentityError`` on duplicate sample/window IDs, duplicate
    composite trial keys, or broken parent-child references.
    """
    seen_samples: set[str] = set()
    for s in samples:
        if s.sample_id in seen_samples:
            raise MetadataIdentityError(f"Duplicate sample_id: {s.sample_id!r}")
        seen_samples.add(s.sample_id)

    trial_keys: set[tuple[Optional[str], Optional[str], Optional[str]]] = set()
    for t in trials:
        if t.trial_id.state == FieldState.KNOWN and t.trial_id.value is None:
            raise MetadataIdentityError("TrialRef with KNOWN state cannot have None trial_id")
        key = t.composite_key
        if key in trial_keys:
            raise MetadataIdentityError(f"Duplicate composite trial key: {key!r}")
        trial_keys.add(key)

    if trials:
        for s in samples:
            tkey = s.composite_trial_key
            if tkey is not None and tkey not in trial_keys:
                raise MetadataIdentityError(
                    f"Sample {s.sample_id!r} references unknown parent trial key {tkey!r}"
                )

    seen_windows: set[str] = set()
    for w in windows:
        if w.window_id in seen_windows:
            raise MetadataIdentityError(f"Duplicate window_id: {w.window_id!r}")
        seen_windows.add(w.window_id)
        if trials and w.parent_trial_key is not None and w.parent_trial_key not in trial_keys:
            raise MetadataIdentityError(
                f"Window {w.window_id!r} references unknown parent trial key {w.parent_trial_key!r}"
            )
