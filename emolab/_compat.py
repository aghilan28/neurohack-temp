"""Runtime compatibility shims for vendored ``foundation`` modules.

The vendored ``foundation`` package was transferred from NeuroVision without
modification to preserve SHA-256 provenance. Several foundation modules import
``preprocessing`` (for canonical JSON and SHA-256 helpers) and ``ml.provenance``
(for content IDs and file hashing).

This module registers lightweight, deterministic implementations of those two
module namespaces in ``sys.modules`` if they are not already present, avoiding
any edits to ``foundation/`` or extra top-level directories in ``D:\\NEUROHACK``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types
from typing import Any

import numpy as np

_DIGEST_CHARS = 16


def _default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj)!r} is not JSON-serializable")


def canonical_json(obj: Any) -> str:
    """Serialize ``obj`` to a canonical JSON string (sorted keys, no whitespace)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def hash_obj(obj: Any) -> str:
    """Return a stable 16-char SHA-256 hex digest of a JSON-serializable object."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()[:_DIGEST_CHARS]


def hash_array(array: np.ndarray) -> str:
    """Return a stable 16-char SHA-256 hex digest of a NumPy array's dtype, shape, and bytes."""
    arr = np.ascontiguousarray(array)
    hasher = hashlib.sha256()
    hasher.update(str(arr.dtype).encode("utf-8"))
    hasher.update(str(arr.shape).encode("utf-8"))
    hasher.update(arr.tobytes())
    return hasher.hexdigest()[:_DIGEST_CHARS]


def full_sha256(data: bytes) -> str:
    """Return the full 64-char SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def content_id(prefix: str, payload: Any) -> str:
    """Return a deterministic prefixed content identifier."""
    return f"{prefix}+{hash_obj(payload)}"


def write_json(path: str, obj: Any) -> str:
    """Write ``obj`` as canonical JSON to ``path`` and return its full SHA-256."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = canonical_json(obj).encode("utf-8")
    with open(path, "wb") as fh:
        fh.write(data)
    return full_sha256(data)


def read_json(path: str) -> Any:
    """Read canonical JSON from ``path``."""
    with open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def sha256_of_file(path: str) -> str:
    """Return the full SHA-256 hex digest of a file's bytes."""
    with open(path, "rb") as fh:
        return full_sha256(fh.read())


def install_foundation_shims() -> None:
    """Register ``preprocessing`` and ``ml.provenance`` in ``sys.modules`` if absent."""
    if "preprocessing" not in sys.modules:
        prep_mod = types.ModuleType("preprocessing")
        prep_mod.__doc__ = "Compatibility shim for vendored foundation provenance imports."
        prep_mod.canonical_json = canonical_json
        prep_mod.hash_obj = hash_obj
        prep_mod.hash_array = hash_array
        prep_mod.full_sha256 = full_sha256
        sys.modules["preprocessing"] = prep_mod

    if "ml" not in sys.modules:
        ml_pkg = types.ModuleType("ml")
        ml_pkg.__path__ = []  # mark as package
        ml_pkg.__doc__ = "Compatibility namespace for vendored foundation imports."
        sys.modules["ml"] = ml_pkg

    if "ml.provenance" not in sys.modules:
        prov_mod = types.ModuleType("ml.provenance")
        prov_mod.__doc__ = "Compatibility shim for vendored foundation provenance imports."
        prov_mod.canonical_json = canonical_json
        prov_mod.hash_obj = hash_obj
        prov_mod.hash_array = hash_array
        prov_mod.full_sha256 = full_sha256
        prov_mod.content_id = content_id
        prov_mod.write_json = write_json
        prov_mod.read_json = read_json
        prov_mod.sha256_of_file = sha256_of_file
        sys.modules["ml.provenance"] = prov_mod
        sys.modules["ml"].provenance = prov_mod
