"""Public API for Phase 6 Evaluation Protocols & Leakage Prevention."""

from __future__ import annotations

from .boundary import SplitBoundary, SplitManifest
from .claims import ClaimLevel, PermittedClaim, derive_permitted_claim
from .context import FoldContext, GuardedTrainData
from .exceptions import (
    ClaimGovernanceError,
    FitAuthorizationError,
    LeakageError,
    SplitEligibilityError,
    SplitError,
    SplitManifestError,
)
from .generator import AdaptiveSplitSelector, SplitPlan
from .grouping import GroupingResolution, resolve_groups
from .leakage import LeakageCheckReport, run_leakage_checks
from .ledger import FitLedger, FitLedgerEntry, OperationCategory
from .nested import NestedSplitPlan, generate_inner_folds
from .protocols import ProtocolID, ProtocolRegistry, ProtocolSpec, create_default_protocol_registry

__all__ = [
    "AdaptiveSplitSelector",
    "ClaimGovernanceError",
    "ClaimLevel",
    "FitAuthorizationError",
    "FitLedger",
    "FitLedgerEntry",
    "FoldContext",
    "GroupingResolution",
    "GuardedTrainData",
    "LeakageCheckReport",
    "LeakageError",
    "NestedSplitPlan",
    "OperationCategory",
    "PermittedClaim",
    "ProtocolID",
    "ProtocolRegistry",
    "ProtocolSpec",
    "SplitBoundary",
    "SplitEligibilityError",
    "SplitError",
    "SplitManifest",
    "SplitManifestError",
    "SplitPlan",
    "create_default_protocol_registry",
    "derive_permitted_claim",
    "generate_inner_folds",
    "resolve_groups",
    "run_leakage_checks",
]
