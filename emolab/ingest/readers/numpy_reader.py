"""Safe NumPy (.npy and .npz) readers rejecting unsafe pickles by default."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np

from foundation.provenance.provenance import sha256_of_file

from emolab.contracts import Field, ProvenanceRecord

from ..exceptions import ReaderExecutionError, UnsafeDatasetError
from ..payload import RawPayload
from .base import BaseReader, detect_file_format


def _check_safe_array(arr: np.ndarray, path: str, key: str = "<root>") -> None:
    if arr.dtype == object or arr.dtype.hasobject:
        raise UnsafeDatasetError(
            f"Rejected object-dtype array {key!r} in {path}; unsafe deserialization blocked",
            context={"path": path, "key": key, "dtype": str(arr.dtype)},
        )


class NpyReader(BaseReader):
    """Safe reader for single-array ``.npy`` files (``allow_pickle=False``)."""

    reader_id = "numpy_npy"
    supported_formats = ("NPY",)

    def can_read(self, source: str | Path) -> bool:
        return detect_file_format(source).detected_format == "NPY"

    def inspect(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        return self._load(source, load_data=False)

    def read(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        return self._load(source, load_data=True)

    def _load(self, source: str | Path, *, load_data: bool) -> RawPayload:
        path = str(source)
        try:
            # mmap_mode='r' allows header/shape inspection without loading large arrays into RAM
            arr_mmap = np.load(path, mmap_mode="r", allow_pickle=False)
        except ValueError as exc:
            if "Object arrays cannot be loaded" in str(exc) or "Python objects in dtype" in str(exc):
                raise UnsafeDatasetError(
                    f"Rejected pickled object array in {path}",
                    context={"path": path},
                ) from exc
            raise ReaderExecutionError(f"Failed to read NPY {path}: {exc}", context={"path": path}) from exc
        except Exception as exc:
            raise ReaderExecutionError(f"Failed to read NPY {path}: {exc}", context={"path": path}) from exc

        _check_safe_array(arr_mmap, path)
        shape = tuple(int(d) for d in arr_mmap.shape)
        dtype_str = str(arr_mmap.dtype)
        data = np.array(arr_mmap, copy=True) if load_data else None
        del arr_mmap

        checksum = sha256_of_file(path)
        return RawPayload(
            source_path=path,
            physical_format="NPY",
            reader_id=self.reader_id,
            checksum_sha256=checksum,
            data=data,
            array_inventory={"<root>": (shape, dtype_str)},
            sampling_frequency=Field.unknown("NPY header has no sampling frequency"),
            channel_labels=Field.unknown("NPY header has no channel labels"),
            channel_units=Field.unknown("NPY header has no channel units"),
            raw_metadata={"shape": shape, "dtype": dtype_str},
            provenance=ProvenanceRecord(
                source_id=Path(path).name,
                source_path=path,
                source_sha256=checksum,
                component=self.reader_id,
            ),
        )


class NpzReader(BaseReader):
    """Safe reader for multi-array ``.npz`` archives (``allow_pickle=False``)."""

    reader_id = "numpy_npz"
    supported_formats = ("NPZ",)

    def can_read(self, source: str | Path) -> bool:
        return detect_file_format(source).detected_format == "NPZ"

    def inspect(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        return self._load(source, options=options, load_data=False)

    def read(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        return self._load(source, options=options, load_data=True)

    def _load(
        self,
        source: str | Path,
        *,
        options: Optional[dict[str, Any]],
        load_data: bool,
    ) -> RawPayload:
        path = str(source)
        opts = options or {}
        array_key: Optional[str] = opts.get("array_key")
        inventory: dict[str, tuple[tuple[int, ...], str]] = {}
        named_arrays: dict[str, np.ndarray] = {}

        try:
            with np.load(path, allow_pickle=False) as archive:
                for key in archive.files:
                    arr = archive[key]
                    _check_safe_array(arr, path, key)
                    inventory[key] = (tuple(int(d) for d in arr.shape), str(arr.dtype))
                    if load_data and (array_key is None or key == array_key):
                        named_arrays[key] = np.array(arr, copy=True)
        except UnsafeDatasetError:
            raise
        except ValueError as exc:
            if "Object arrays cannot be loaded" in str(exc):
                raise UnsafeDatasetError(f"Rejected pickled object array in {path}", context={"path": path}) from exc
            raise ReaderExecutionError(f"Failed to read NPZ {path}: {exc}", context={"path": path}) from exc
        except Exception as exc:
            raise ReaderExecutionError(f"Failed to read NPZ {path}: {exc}", context={"path": path}) from exc

        selected_data = None
        if load_data and array_key is not None:
            if array_key not in named_arrays:
                raise ReaderExecutionError(
                    f"Requested array_key {array_key!r} not found in {path}; available: {sorted(inventory.keys())}",
                    context={"path": path, "available": sorted(inventory.keys())},
                )
            selected_data = named_arrays[array_key]

        checksum = sha256_of_file(path)
        return RawPayload(
            source_path=path,
            physical_format="NPZ",
            reader_id=self.reader_id,
            checksum_sha256=checksum,
            data=selected_data,
            named_arrays=named_arrays,
            array_inventory=inventory,
            sampling_frequency=Field.unknown("NPZ archive requires explicit sfreq or metadata key"),
            channel_labels=Field.unknown("NPZ archive requires explicit channel_labels"),
            channel_units=Field.unknown("NPZ archive requires explicit units"),
            raw_metadata={"keys": sorted(inventory.keys()), "selected_key": array_key},
            provenance=ProvenanceRecord(
                source_id=Path(path).name,
                source_path=path,
                source_sha256=checksum,
                component=self.reader_id,
            ),
        )
