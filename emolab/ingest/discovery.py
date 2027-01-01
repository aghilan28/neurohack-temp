"""Safe dataset discovery, bounded traversal, and multi-role file inventory."""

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


class FileRole(str, Enum):
    """Detailed Phase 2 candidate file role classification."""

    RAW_EEG = "raw_eeg"
    PREPROCESSED_EEG = "preprocessed_eeg"
    PRE_EXTRACTED_FEATURES = "pre_extracted_features"
    METADATA_TABLE = "metadata_table"
    LABELS_OR_RATINGS = "labels_or_ratings"
    EVENTS_OR_ANNOTATIONS = "events_or_annotations"
    SIDECAR = "sidecar"
    AUXILIARY_PHYSIOLOGICAL = "auxiliary_physiological"
    DOCUMENTATION = "documentation"
    UNRECOGNIZED = "unrecognized"


class ClassificationConfidence(str, Enum):
    CONFIRMED = "confirmed"
    PROBABLE = "probable"
    UNRESOLVED = "unresolved"


_SIGNAL_EXTS = {".edf", ".bdf", ".fif", ".set"}
_CONTAINER_EXTS = {".npy", ".npz", ".mat", ".h5", ".hdf5"}
_TABULAR_EXTS = {".csv", ".tsv"}
_SIDECAR_EXTS = {".json", ".yaml", ".yml"}
_DOC_EXTS = {".md", ".rst", ".txt", ".pdf"}
_META_HINTS = ("meta", "subject", "participant", "session", "info", "channel", "chan", "participants", "scans")
_LABEL_HINTS = ("label", "target", "emotion", "rating", "score", "valence", "arousal")
_EVENT_HINTS = ("event", "events", "annotation", "annotations", "marker", "markers", "trigger")
_AUX_HINTS = ("physio", "ecg", "eog", "emg", "gsr", "eda", "resp", "ppg", "aux")
_PREP_HINTS = ("prep", "preproc", "clean", "filtered", "ica", "epoch", "epoched")
_DOC_HINTS = ("readme", "license", "changelog", "citation", "description", "dataset_description")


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
    role: FileRole = FileRole.UNRECOGNIZED
    confidence: ClassificationConfidence = ClassificationConfidence.UNRESOLVED
    is_hidden: bool = False


@dataclass(frozen=True)
class DatasetDiscoveryResult:
    root_path: str
    is_single_file: bool
    files: tuple[FileInventoryEntry, ...]
    duplicate_filenames: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    directories: tuple[str, ...] = field(default_factory=tuple)
    limit_reached: bool = False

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


def _classify_file_with_role(path: Path) -> tuple[FileCategory, FileRole, ClassificationConfidence]:
    ext = path.suffix.lower()
    stem = path.stem.lower()
    if ext in _SIGNAL_EXTS:
        if any(h in stem for h in _AUX_HINTS):
            return FileCategory.SIGNAL, FileRole.AUXILIARY_PHYSIOLOGICAL, ClassificationConfidence.PROBABLE
        if any(h in stem for h in _PREP_HINTS):
            return FileCategory.SIGNAL, FileRole.PREPROCESSED_EEG, ClassificationConfidence.PROBABLE
        return FileCategory.SIGNAL, FileRole.RAW_EEG, ClassificationConfidence.CONFIRMED
    if ext in _CONTAINER_EXTS:
        if any(h in stem for h in _LABEL_HINTS):
            return FileCategory.CONTAINER, FileRole.LABELS_OR_RATINGS, ClassificationConfidence.PROBABLE
        if any(h in stem for h in _PREP_HINTS):
            return FileCategory.CONTAINER, FileRole.PREPROCESSED_EEG, ClassificationConfidence.PROBABLE
        return FileCategory.CONTAINER, FileRole.UNRECOGNIZED, ClassificationConfidence.UNRESOLVED
    if ext in _TABULAR_EXTS:
        if any(h in stem for h in _EVENT_HINTS):
            return FileCategory.LABEL, FileRole.EVENTS_OR_ANNOTATIONS, ClassificationConfidence.PROBABLE
        if any(h in stem for h in _LABEL_HINTS):
            return FileCategory.LABEL, FileRole.LABELS_OR_RATINGS, ClassificationConfidence.PROBABLE
        if any(h in stem for h in _META_HINTS):
            return FileCategory.METADATA, FileRole.METADATA_TABLE, ClassificationConfidence.PROBABLE
        if any(h in stem for h in _AUX_HINTS):
            return FileCategory.FEATURE, FileRole.AUXILIARY_PHYSIOLOGICAL, ClassificationConfidence.PROBABLE
        return FileCategory.FEATURE, FileRole.PRE_EXTRACTED_FEATURES, ClassificationConfidence.PROBABLE
    if ext in _SIDECAR_EXTS:
        if any(h in stem for h in _DOC_HINTS):
            return FileCategory.IGNORED, FileRole.DOCUMENTATION, ClassificationConfidence.CONFIRMED
        if any(h in stem for h in _LABEL_HINTS):
            return FileCategory.LABEL, FileRole.SIDECAR, ClassificationConfidence.PROBABLE
        if any(h in stem for h in _META_HINTS):
            return FileCategory.METADATA, FileRole.SIDECAR, ClassificationConfidence.PROBABLE
        return FileCategory.IGNORED, FileRole.SIDECAR, ClassificationConfidence.PROBABLE
    if ext in _DOC_EXTS or any(h in stem for h in _DOC_HINTS):
        return FileCategory.IGNORED, FileRole.DOCUMENTATION, ClassificationConfidence.CONFIRMED
    return FileCategory.UNSUPPORTED, FileRole.UNRECOGNIZED, ClassificationConfidence.UNRESOLVED


def _classify_file(path: Path) -> FileCategory:
    return _classify_file_with_role(path)[0]


def discover_dataset(
    source: str | Path,
    *,
    exclude_names: Iterable[str] = ("__pycache__", ".git", ".venv"),
    include_extensions: Optional[Iterable[str]] = None,
    max_files: int = 10_000,
    max_depth: int = 16,
    follow_symlinks: bool = False,
    allow_empty: bool = False,
) -> DatasetDiscoveryResult:
    """Safely inventory files under ``source`` within bounded traversal limits."""
    root = Path(source)
    if not root.exists():
        raise DatasetDiscoveryError(
            f"Dataset path does not exist: {root}",
            context={"path": str(root)},
        )

    include_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in include_extensions} if include_extensions else None
    exclude_set = set(exclude_names)
    root_resolved = root.resolve()

    if root.is_file():
        try:
            size = root.stat().st_size
            cat, role, conf = _classify_file_with_role(root)
            entry = FileInventoryEntry(
                path=str(root),
                relative_path=root.name,
                filename=root.name,
                extension=root.suffix.lower(),
                size_bytes=size,
                category=cat,
                role=role,
                confidence=conf,
                is_hidden=root.name.startswith("."),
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
                is_hidden=root.name.startswith("."),
            )
        return DatasetDiscoveryResult(root_path=str(root), is_single_file=True, files=(entry,))

    entries: list[FileInventoryEntry] = []
    dirs: list[str] = []
    name_counts: dict[str, int] = {}
    warnings: list[str] = []
    limit_reached = False

    for dirpath, dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
        rel_dir = os.path.relpath(dirpath, root)
        depth = 0 if rel_dir == "." else len(Path(rel_dir).parts)
        if depth >= max_depth:
            if dirnames:
                limit_reached = True
                warnings.append(f"Directory traversal depth limit ({max_depth}) reached at {rel_dir}")
            dirnames[:] = []
        else:
            safe_dirs: list[str] = []
            for d in sorted(dirnames):
                if d in exclude_set:
                    continue
                dpath = Path(dirpath) / d
                if dpath.is_symlink() and not follow_symlinks:
                    warnings.append(f"Skipped symlink directory: {os.path.relpath(dpath, root)}")
                    continue
                if not dpath.resolve().is_relative_to(root_resolved):
                    warnings.append(f"Blocked directory escaping dataset root: {d}")
                    continue
                safe_dirs.append(d)
            dirnames[:] = safe_dirs

        if rel_dir != ".":
            dirs.append(rel_dir)

        for fname in sorted(filenames):
            if len(entries) >= max_files:
                limit_reached = True
                warnings.append(f"File inventory limit ({max_files}) reached; remaining files omitted")
                break
            fpath = Path(dirpath) / fname
            if fpath.is_symlink() and not follow_symlinks:
                warnings.append(f"Skipped symlink file: {os.path.relpath(fpath, root)}")
                continue
            try:
                if not fpath.resolve().is_relative_to(root_resolved):
                    warnings.append(f"Blocked file escaping dataset root: {fname}")
                    continue
            except OSError as exc:
                warnings.append(f"Could not resolve {fname}: {exc}")
                continue
            ext = fpath.suffix.lower()
            if include_set is not None and ext not in include_set:
                continue
            rel = Path(os.path.relpath(fpath, root)).as_posix()
            name_counts[fname] = name_counts.get(fname, 0) + 1
            try:
                size = fpath.stat().st_size
                cat, role, conf = _classify_file_with_role(fpath)
                entries.append(
                    FileInventoryEntry(
                        path=str(fpath),
                        relative_path=rel,
                        filename=fname,
                        extension=ext,
                        size_bytes=size,
                        category=cat,
                        role=role,
                        confidence=conf,
                        is_hidden=fname.startswith("."),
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
                        is_hidden=fname.startswith("."),
                    )
                )
        if limit_reached:
            break

    if not entries and not allow_empty:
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
        limit_reached=limit_reached,
    )
