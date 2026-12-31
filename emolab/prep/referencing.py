"""EEG referencing engine (common average, linked mastoids, explicit channels)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from foundation.signal_processing.filtering.filters import FilteringEngine, FilteringError

from emolab.contracts import ChannelMeta, RepresentationType

from .exceptions import ReferencingError


@dataclass(frozen=True)
class ReferenceResult:
    data: np.ndarray
    scheme: str
    reference_channels: tuple[str, ...]
    params: dict[str, Any]


def apply_reference(
    data: np.ndarray,
    rep: RepresentationType,
    channels: tuple[ChannelMeta, ...],
    *,
    scheme: str = "average",
    reference_channels: tuple[str, ...] = (),
) -> ReferenceResult:
    """Apply configured EEG reference without silently substituting schemes."""
    if rep == RepresentationType.PRE_EXTRACTED_FEATURES:
        raise ReferencingError("EEG referencing is not applicable to pre_extracted_features")

    arr = np.ascontiguousarray(data, dtype=np.float64)
    eng = FilteringEngine()
    norm_scheme = scheme.strip().lower()

    if norm_scheme == "average":
        try:
            if rep == RepresentationType.CONTINUOUS_EEG:
                out, _ = eng.reference(arr, method="average")
            else:
                out = np.stack([eng.reference(arr[i], method="average")[0] for i in range(arr.shape[0])], axis=0)
        except FilteringError as exc:
            raise ReferencingError(str(exc)) from exc
        return ReferenceResult(
            data=out,
            scheme="average",
            reference_channels=(),
            params={"scheme": "average"},
        )

    if norm_scheme in {"linked_mastoids", "channels"}:
        req = reference_channels or (("M1", "M2") if norm_scheme == "linked_mastoids" else ())
        if not req:
            raise ReferencingError(f"Reference scheme {scheme!r} requires explicit reference_channels")
        if not channels:
            raise ReferencingError(f"Channel metadata required for reference scheme {scheme!r}")
        ch_map = {ch.original_label.lower(): ch.index for ch in channels}
        missing = [r for r in req if r.lower() not in ch_map]
        if missing:
            raise ReferencingError(
                f"Required reference channels missing: {missing}",
                context={"missing": missing, "available": [ch.original_label for ch in channels]},
            )
        idx = [ch_map[r.lower()] for r in req]
        if rep == RepresentationType.CONTINUOUS_EEG:
            ref_sig = arr[idx].mean(axis=0, keepdims=True)
            out = arr - ref_sig
        else:
            ref_sig = arr[:, idx, :].mean(axis=1, keepdims=True)
            out = arr - ref_sig
        return ReferenceResult(
            data=out,
            scheme=norm_scheme,
            reference_channels=tuple(req),
            params={"scheme": norm_scheme, "reference_channels": list(req)},
        )

    raise ReferencingError(f"Unsupported reference scheme: {scheme!r}")
