"""Safe dataset discovery and file inventory."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Iterable, Optional

from .exceptions import DatasetDiscoveryError


class FileCategory(str, Enum):
    SIGNAL = "signal"
    FEATURE = "feature"
    METADATA = "metadata"
    LABEL = "label"
    CONTAINER = "container"
    UNSUPPORTED = "unsupported"
    IGNORED = "ignored"


_SIGNAL_EXTS = {".edf", ".bdf", ".fif", ".set"}
_CONTAINER_EXTS = {".npy", ".npz", ".mat", ".h5", ".hdf5"}
_TABULAR_EXTS = {".csv", ".tsv"}
_META_HINTS = ("meta", "subject", "participant", "session", "info", "channel", "chan")
_LABEL_HINTS = ("label", "target", "emotion", "rating", "score", "annotation")


@dataclass(frozen=True)
class FileInventoryEntry:
    path: str
    relative_path: str
    filename: str
    extension: str
    size_bytes: int
    category: FileCategory
    accessible: bool = True
    error: Optional[str] = None


@dataclass(frozen=True)
class DatasetDiscoveryResult:
    root_path: str
    is_single_file: bool
    files: tuple[FileInventoryEntry, ...]
    duplicate_filenames: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    directories: tuple[str, ...] = field(default_factory=tuple)

    @property
    def total_files(self) -> int:
        return len(self.files)

    @property
    def candidate_data_files(self) -> tuple[FileInventoryEntry, ...]:
        return tuple(
            f for f in self.files
            if f.accessible and f.category in {
                FileCategory.SIGNAL, FileCategory.CONTAINER, FileCategory.FEATURE, FileCategory.LABEL, FileCategory.METADATA
            }
        )


def _classify_file(path: Path) -> FileCategory:
    ext = path.suffix.lower()
    stem = path.stem.lower()
    if ext in _SIGNAL_EXTS:
        return FileCategory.SIGNAL
    if ext in _CONTAINER_EXTS:
        return FileCategory.CONTAINER
    if ext in _TABULAR_EXTS:
        if any(h in stem for h in _LABEL_HINTS):
            return FileCategory.LABEL
        if any(h in stem for h in _META_HINTS):
            return FileCategory.METADATA
        return FileCategory.FEATURE
    if ext in {".json", ".yaml", ".yml", ".txt"}:
        if any(h in stem for h in _LABEL_HINTS):
            return FileCategory.LABEL
        if any(h in stem for h in _META_HINTS):
            return FileCategory.METADATA
        return FileCategory.IGNORED
    return FileCategory.UNSUPPORTED


def discover_dataset(
    source: str | Path,
    *,
    exclude_names: Iterable[str] = ("__pycache__", ".git", ".venv"),
    include_extensions: Optional[Iterable[str]] = None,
) -> DatasetDiscoveryResult:
    """Safely inventory files under ``source`` without modifying or executing them."""
    root = Path(source)
    if not root.exists():
        raise DatasetDiscoveryError(
            f"Dataset path does not exist: {root}",
            context={"path": str(root)},
        )

    include_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in include_extensions} if include_extensions else None
    exclude_set = set(exclude_names)

    if root.is_file():
        try:
            size = root.stat().st_size
            entry = FileInventoryEntry(
                path=str(root),
                relative_path=root.name,
                filename=root.name,
                extension=root.suffix.lower(),
                size_bytes=size,
                category=_classify_file(root),
            )
        except OSError as exc:
            entry = FileInventoryEntry(
                path=str(root),
                relative_path=root.name,
                filename=root.name,
                extension=root.suffix.lower(),
                size_bytes=0,
                category=FileCategory.UNSUPPORTED,
                accessible=False,
                error=str(exc),
            )
        return DatasetDiscoveryResult(root_path=str(root), is_single_file=True, files=(entry,))

    entries: list[FileInventoryEntry] = []
    dirs: list[str] = []
    name_counts: dict[str, int] = {}
    warnings: list[str] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in exclude_set)
        rel_dir = os.path.relpath(dirpath, root)
        if rel_dir != ".":
            dirs.append(rel_dir)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            ext = fpath.suffix.lower()
            if include_set is not None and ext not in include_set:
                continue
            rel = os.path.relpath(fpath, root)
            name_counts[fname] = name_counts.get(fname, 0) + 1
            try:
                size = fpath.stat().st_size
                cat = _classify_file(fpath)
                entries.append(
                    FileInventoryEntry(
                        path=str(fpath),
                        relative_path=rel,
                        filename=fname,
                        extension=ext,
                        size_bytes=size,
                        category=cat,
                    )
                )
            except OSError as exc:
                entries.append(
                    FileInventoryEntry(
                        path=str(fpath),
                        relative_path=rel,
                        filename=fname,
                        extension=ext,
                        size_bytes=0,
                        category=FileCategory.UNSUPPORTED,
                        accessible=False,
                        error=str(exc),
                    )
                )

    if not entries:
        raise DatasetDiscoveryError(
            f"Dataset directory is empty (no matching files): {root}",
            context={"path": str(root)},
        )

    dups = tuple(sorted(k for k, v in name_counts.items() if v > 1))
    if dups:
        warnings.append(f"Duplicate filenames across subdirectories: {list(dups)}")

    return DatasetDiscoveryResult(
        root_path=str(root),
        is_single_file=False,
        files=tuple(entries),
        duplicate_filenames=dups,
        warnings=tuple(warnings),
        directories=tuple(sorted(dirs)),
    )
