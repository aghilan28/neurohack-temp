"""Atomic, SHA-256-verified per-subject disk cache (strictly split-independent)."""

from __future__ import annotations

import json
import os
import pickle
import tempfile
from pathlib import Path
from typing import Any, Optional

from emolab.config import get_logger
from emolab.tracking import canonical_json, full_sha256_bytes, full_sha256_file

_logger = get_logger(__name__)
_CACHE_PIPELINE_VERSION = "emolab_p2_v1"


def build_subject_cache_key(
    *,
    stage: str,
    dataset_id: str,
    subject_id: str,
    source_sha256: str,
    preprocessing_config: dict[str, Any],
    signal_config: dict[str, Any],
    window_sec: float,
    overlap: float,
    feature_config: Optional[dict[str, Any]] = None,
    label_config: Optional[dict[str, Any]] = None,
) -> str:
    """Build a deterministic SHA-256 cache key from all split-independent dependencies."""
    payload = {
        "pipeline_version": _CACHE_PIPELINE_VERSION,
        "stage": stage,
        "dataset_id": dataset_id,
        "subject_id": subject_id,
        "source_sha256": source_sha256,
        "preprocessing_config": preprocessing_config,
        "signal_config": signal_config,
        "window_sec": float(window_sec),
        "overlap": float(overlap),
        "feature_config": feature_config or {},
        "label_config": label_config or {},
    }
    return full_sha256_bytes(canonical_json(payload).encode("utf-8"))


class SubjectDiskCache:
    """Atomic, corruption-detecting per-subject cache using temp-file + os.replace."""

    def __init__(self, cache_dir: str | Path = ".cache/emolab") -> None:
        self.cache_dir = Path(cache_dir)

    def _paths(self, key: str) -> tuple[Path, Path, Path]:
        sub = self.cache_dir / key[:2]
        return sub / f"{key}.pkl", sub / f"{key}.sha256", sub / f"{key}.meta.json"

    def get(self, key: str) -> Optional[Any]:
        """Return cached object if present and SHA-256 verified; evict and return None on corruption."""
        data_p, sha_p, meta_p = self._paths(key)
        if not data_p.exists() or not sha_p.exists():
            return None
        try:
            expected_sha = sha_p.read_text(encoding="utf-8").strip()
            actual_sha = full_sha256_file(data_p)
            if not expected_sha or actual_sha != expected_sha:
                _logger.warning("Cache corruption detected for key %s; evicting entry", key[:12])
                self.evict(key)
                return None
            with open(data_p, "rb") as fh:
                return pickle.load(fh)
        except Exception as exc:
            _logger.warning("Failed reading cache key %s (%s); evicting entry", key[:12], exc)
            self.evict(key)
            return None

    def put(self, key: str, value: Any, *, metadata: Optional[dict[str, Any]] = None) -> Path:
        """Atomically write cache payload, SHA-256 digest, and inspectable metadata."""
        data_p, sha_p, meta_p = self._paths(key)
        data_p.parent.mkdir(parents=True, exist_ok=True)

        fd, tmp_name = tempfile.mkstemp(dir=str(data_p.parent), prefix=f".{key[:12]}_", suffix=".tmp")
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(value, fh, protocol=pickle.HIGHEST_PROTOCOL)
            digest = full_sha256_file(tmp_path)
            os.replace(str(tmp_path), str(data_p))
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        fd_s, tmp_sha = tempfile.mkstemp(dir=str(data_p.parent), prefix=f".{key[:12]}_", suffix=".sha.tmp")
        try:
            with os.fdopen(fd_s, "w", encoding="utf-8") as fh:
                fh.write(digest)
            os.replace(tmp_sha, str(sha_p))
        except Exception:
            Path(tmp_sha).unlink(missing_ok=True)
            raise

        if metadata is not None:
            fd_m, tmp_meta = tempfile.mkstemp(dir=str(data_p.parent), prefix=f".{key[:12]}_", suffix=".meta.tmp")
            try:
                with os.fdopen(fd_m, "w", encoding="utf-8") as fh:
                    fh.write(json.dumps({"cache_key": key, "sha256": digest, **metadata}, indent=2, sort_keys=True))
                os.replace(tmp_meta, str(meta_p))
            except Exception:
                Path(tmp_meta).unlink(missing_ok=True)
                raise

        return data_p

    def evict(self, key: str) -> None:
        data_p, sha_p, meta_p = self._paths(key)
        for p in (data_p, sha_p, meta_p):
            p.unlink(missing_ok=True)
