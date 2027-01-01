"""Claim-strength governance derived from verified identities and executed splits."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict

from .protocols import ProtocolID


class ClaimLevel(str, Enum):
    SUBJECT_GENERALIZATION = "subject_generalization"
    WITHIN_SUBJECT_SESSION = "within_subject_session"
    WITHIN_SESSION_TRIAL = "within_session_trial"
    STIMULUS_DISJOINT = "stimulus_disjoint"
    DOUBLE_DISJOINT = "double_disjoint"
    EXPLORATORY_ONLY = "exploratory_only"


class PermittedClaim(BaseModel):
    model_config = ConfigDict(frozen=True)

    requested_protocol: str
    executed_protocol: str
    claim_level: ClaimLevel
    allowed_axes: tuple[str, ...]
    prohibited_claims: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    exploratory_only: bool = False
    stimulus_confounded: bool = False


def derive_permitted_claim(
    *,
    requested_protocol: str,
    executed_protocol: ProtocolID,
    enforced_keys: tuple[str, ...],
    n_groups: int,
    shared_stimulus_uncontrolled: bool = False,
) -> PermittedClaim:
    """Derive supported generalisation claims strictly from verified split guarantees."""
    warnings: list[str] = []
    if n_groups < 5 and executed_protocol != ProtocolID.P10_EXPLORATORY:
        warnings.append(f"Low group count (n_groups={n_groups}); strong generalisation headline restricted.")
    if shared_stimulus_uncontrolled and executed_protocol in {
        ProtocolID.P01_LOSO, ProtocolID.P03_GROUP_KFOLD, ProtocolID.P04_STRATIFIED_GROUP_KFOLD, ProtocolID.P05_GROUP_SHUFFLE_SPLIT
    }:
        warnings.append("Shared stimuli across subjects are uncontrolled without DoubleDisjoint (P09).")

    if executed_protocol == ProtocolID.P09_DOUBLE_DISJOINT and {"subject_id", "stimulus_id"}.issubset(enforced_keys):
        return PermittedClaim(
            requested_protocol=requested_protocol,
            executed_protocol=executed_protocol.value,
            claim_level=ClaimLevel.DOUBLE_DISJOINT,
            allowed_axes=("subject_id", "stimulus_id"),
            prohibited_claims=(),
            warnings=tuple(warnings),
        )

    if executed_protocol in {
        ProtocolID.P01_LOSO, ProtocolID.P03_GROUP_KFOLD, ProtocolID.P04_STRATIFIED_GROUP_KFOLD, ProtocolID.P05_GROUP_SHUFFLE_SPLIT
    } and "subject_id" in enforced_keys:
        return PermittedClaim(
            requested_protocol=requested_protocol,
            executed_protocol=executed_protocol.value,
            claim_level=ClaimLevel.SUBJECT_GENERALIZATION,
            allowed_axes=("subject_id",),
            prohibited_claims=("stimulus_generalization",) if shared_stimulus_uncontrolled else (),
            warnings=tuple(warnings),
            stimulus_confounded=shared_stimulus_uncontrolled,
        )

    if executed_protocol == ProtocolID.P06_SESSION_DISJOINT and "session_id" in enforced_keys:
        return PermittedClaim(
            requested_protocol=requested_protocol,
            executed_protocol=executed_protocol.value,
            claim_level=ClaimLevel.WITHIN_SUBJECT_SESSION,
            allowed_axes=("session_id",),
            prohibited_claims=("subject_generalization",),
            warnings=tuple(warnings),
        )

    if executed_protocol == ProtocolID.P07_TRIAL_DISJOINT and "trial_id" in enforced_keys:
        return PermittedClaim(
            requested_protocol=requested_protocol,
            executed_protocol=executed_protocol.value,
            claim_level=ClaimLevel.WITHIN_SESSION_TRIAL,
            allowed_axes=("trial_id",),
            prohibited_claims=("subject_generalization", "session_generalization"),
            warnings=tuple(warnings),
        )

    if executed_protocol == ProtocolID.P08_STIMULUS_DISJOINT and "stimulus_id" in enforced_keys:
        return PermittedClaim(
            requested_protocol=requested_protocol,
            executed_protocol=executed_protocol.value,
            claim_level=ClaimLevel.STIMULUS_DISJOINT,
            allowed_axes=("stimulus_id",),
            prohibited_claims=("subject_generalization",),
            warnings=tuple(warnings),
        )

    return PermittedClaim(
        requested_protocol=requested_protocol,
        executed_protocol=executed_protocol.value,
        claim_level=ClaimLevel.EXPLORATORY_ONLY,
        allowed_axes=(),
        prohibited_claims=("subject_generalization", "session_generalization", "trial_generalization"),
        warnings=tuple(warnings) + ("EXPLORATORY ONLY: No cross-subject or cross-session generalisation claim permitted.",),
        exploratory_only=True,
    )
