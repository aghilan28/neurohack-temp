"""P01-P10 Evaluation Protocol Registry."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict

from .exceptions import SplitEligibilityError


class ProtocolID(str, Enum):
    P01_LOSO = "P01"
    P02_LEAVE_ONE_GROUP_OUT = "P02"
    P03_GROUP_KFOLD = "P03"
    P04_STRATIFIED_GROUP_KFOLD = "P04"
    P05_GROUP_SHUFFLE_SPLIT = "P05"
    P06_SESSION_DISJOINT = "P06"
    P07_TRIAL_DISJOINT = "P07"
    P08_STIMULUS_DISJOINT = "P08"
    P09_DOUBLE_DISJOINT = "P09"
    P10_EXPLORATORY = "P10"


class ProtocolSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    protocol_id: ProtocolID
    name: str
    required_keys: tuple[str, ...]
    min_groups: int
    requires_stratification: bool = False
    is_exploratory: bool = False
    description: str = ""


class ProtocolRegistry:
    """Central registry of evaluation protocols (preserving P01-P10)."""

    def __init__(self) -> None:
        self._specs: dict[str, ProtocolSpec] = {}

    def register(self, spec: ProtocolSpec) -> None:
        pid = spec.protocol_id.value
        if pid in self._specs:
            raise ValueError(f"Duplicate protocol registration: {pid!r}")
        self._specs[pid] = spec

    def get(self, protocol_id: str | ProtocolID) -> ProtocolSpec:
        key = protocol_id.value if isinstance(protocol_id, ProtocolID) else str(protocol_id).upper()
        if key not in self._specs:
            raise SplitEligibilityError(f"Unknown evaluation protocol: {protocol_id!r}")
        return self._specs[key]

    def list_protocols(self) -> tuple[str, ...]:
        return tuple(sorted(self._specs.keys()))


def create_default_protocol_registry() -> ProtocolRegistry:
    reg = ProtocolRegistry()
    specs = (
        ProtocolSpec(
            protocol_id=ProtocolID.P01_LOSO,
            name="LOSO",
            required_keys=("subject_id",),
            min_groups=3,
            description="Leave-One-Subject-Out cross-validation",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P02_LEAVE_ONE_GROUP_OUT,
            name="LeaveOneGroupOut",
            required_keys=("group_id",),
            min_groups=3,
            description="Leave-One-Group-Out over an explicitly declared group key",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P03_GROUP_KFOLD,
            name="GroupKFold",
            required_keys=("subject_id",),
            min_groups=2,
            description="Group K-Fold preserving subject boundaries",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P04_STRATIFIED_GROUP_KFOLD,
            name="StratifiedGroupKFold",
            required_keys=("subject_id",),
            min_groups=2,
            requires_stratification=True,
            description="Stratified Group K-Fold preserving subject boundaries",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P05_GROUP_SHUFFLE_SPLIT,
            name="GroupShuffleSplit",
            required_keys=("subject_id",),
            min_groups=3,
            description="Repeated deterministic group shuffle split",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P06_SESSION_DISJOINT,
            name="SessionDisjoint",
            required_keys=("subject_id", "session_id"),
            min_groups=2,
            description="Session-disjoint split (composite subject+session key)",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P07_TRIAL_DISJOINT,
            name="TrialDisjoint",
            required_keys=("subject_id", "session_id", "trial_id"),
            min_groups=2,
            description="Trial-disjoint split (composite subject+session+trial key)",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P08_STIMULUS_DISJOINT,
            name="StimulusDisjoint",
            required_keys=("stimulus_id",),
            min_groups=3,
            description="Stimulus-disjoint split",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P09_DOUBLE_DISJOINT,
            name="DoubleDisjoint",
            required_keys=("subject_id", "stimulus_id"),
            min_groups=3,
            description="Subject- and stimulus-disjoint split",
        ),
        ProtocolSpec(
            protocol_id=ProtocolID.P10_EXPLORATORY,
            name="Exploratory",
            required_keys=(),
            min_groups=1,
            is_exploratory=True,
            description="Exploratory split only (no generalization claim)",
        ),
    )
    for s in specs:
        reg.register(s)
    return reg
