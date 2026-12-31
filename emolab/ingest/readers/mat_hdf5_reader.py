"""MATLAB (.mat v5 / v7.3) and HDF5 (.h5 / .hdf5) readers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import h5py
import numpy as np
from scipy.io import loadmat, whosmat

from foundation.provenance.provenance import sha256_of_file

from emolab.contracts import Field, ProvenanceRecord

from ..exceptions import ReaderExecutionError
from ..payload import RawPayload
from .base import BaseReader, detect_file_format


def _is_hdf5(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(8) == b"\x89HDF\r\n\x1a\n"


class MatReader(BaseReader):
    """Reads MATLAB v5 (via ``scipy.io``) and MATLAB v7.3 (via ``h5py``)."""

    reader_id = "scipy_h5py_mat"
    supported_formats = ("MAT",)

    def can_read(self, source: str | Path) -> bool:
        return detect_file_format(source).detected_format == "MAT"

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
        var_key: Optional[str] = opts.get("variable_key") or opts.get("array_key")
        inventory: dict[str, tuple[tuple[int, ...], str]] = {}
        named_arrays: dict[str, np.ndarray] = {}

        if _is_hdf5(path):
            backend = "h5py_v73"
            try:
                with h5py.File(path, "r") as hf:
                    def _visit(name: str, obj: Any) -> None:
                        if isinstance(obj, h5py.Dataset):
                            inventory[name] = (tuple(int(d) for d in obj.shape), str(obj.dtype))
                    hf.visititems(_visit)
                    if load_data:
                        keys = [var_key] if var_key else list(inventory.keys())
                        for k in keys:
                            if k not in inventory:
                                raise ReaderExecutionError(
                                    f"MAT v7.3 variable {k!r} not found in {path}",
                                    context={"path": path, "available": sorted(inventory.keys())},
                                )
                            arr = np.asarray(hf[k])
                            if np.issubdtype(arr.dtype, np.number):
                                named_arrays[k] = arr
            except ReaderExecutionError:
                raise
            except Exception as exc:
                raise ReaderExecutionError(f"Failed to read MAT v7.3 {path}: {exc}", context={"path": path}) from exc
        else:
            backend = "scipy_v5"
            try:
                for name, shape, dtype_cls in whosmat(path):
                    if not name.startswith("__"):
                        inventory[name] = (tuple(int(d) for d in shape), str(dtype_cls))
                if load_data:
                    mat_dict = loadmat(path, simplify_cells=False)
                    keys = [var_key] if var_key else [k for k in mat_dict if not k.startswith("__")]
                    for k in keys:
                        if k not in mat_dict:
                            raise ReaderExecutionError(
                                f"MAT v5 variable {k!r} not found in {path}",
                                context={"path": path, "available": sorted(inventory.keys())},
                            )
                        val = mat_dict[k]
                        if isinstance(val, np.ndarray) and (np.issubdtype(val.dtype, np.number) or val.dtype.kind in {"U", "S"}):
                            named_arrays[k] = val
            except ReaderExecutionError:
                raise
            except Exception as exc:
                raise ReaderExecutionError(f"Failed to read MAT v5 {path}: {exc}", context={"path": path}) from exc

        selected = named_arrays.get(var_key) if var_key else None
        checksum = sha256_of_file(path)
        return RawPayload(
            source_path=path,
            physical_format="MAT",
            reader_id=self.reader_id,
            checksum_sha256=checksum,
            data=selected,
            named_arrays=named_arrays,
            array_inventory=inventory,
            sampling_frequency=Field.unknown("MAT file requires explicit sfreq or metadata variable"),
            channel_labels=Field.unknown("MAT file requires explicit channel_labels"),
            channel_units=Field.unknown("MAT file requires explicit units"),
            raw_metadata={"backend": backend, "variables": sorted(inventory.keys()), "selected_key": var_key},
            provenance=ProvenanceRecord(
                source_id=Path(path).name,
                source_path=path,
                source_sha256=checksum,
                component=self.reader_id,
            ),
        )


class Hdf5Reader(BaseReader):
    """Reads HDF5 (.h5 / .hdf5) files lazily via ``h5py``."""

    reader_id = "h5py_hdf5"
    supported_formats = ("HDF5",)

    def can_read(self, source: str | Path) -> bool:
        return detect_file_format(source).detected_format == "HDF5"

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
        ds_path: Optional[str] = opts.get("dataset_path") or opts.get("array_key")
        inventory: dict[str, tuple[tuple[int, ...], str]] = {}
        groups: list[str] = []
        attrs: dict[str, Any] = {}
        named_arrays: dict[str, np.ndarray] = {}

        try:
            with h5py.File(path, "r") as hf:
                attrs = {str(k): str(v) for k, v in hf.attrs.items()}
                def _visit(name: str, obj: Any) -> None:
                    if isinstance(obj, h5py.Group):
                        groups.append(name)
                    elif isinstance(obj, h5py.Dataset):
                        inventory[name] = (tuple(int(d) for d in obj.shape), str(obj.dtype))
                hf.visititems(_visit)
                if load_data:
                    keys = [ds_path] if ds_path else list(inventory.keys())
                    for k in keys:
                        if k not in inventory:
                            raise ReaderExecutionError(
                                f"HDF5 dataset {k!r} not found in {path}",
                                context={"path": path, "available": sorted(inventory.keys())},
                            )
                        arr = np.asarray(hf[k])
                        if np.issubdtype(arr.dtype, np.number) or arr.dtype.kind in {"U", "S"}:
                            named_arrays[k] = arr
        except ReaderExecutionError:
            raise
        except Exception as exc:
            raise ReaderExecutionError(f"Failed to read HDF5 {path}: {exc}", context={"path": path}) from exc

        selected = named_arrays.get(ds_path) if ds_path else None
        checksum = sha256_of_file(path)
        return RawPayload(
            source_path=path,
            physical_format="HDF5",
            reader_id=self.reader_id,
            checksum_sha256=checksum,
            data=selected,
            named_arrays=named_arrays,
            array_inventory=inventory,
            sampling_frequency=Field.unknown("HDF5 requires explicit sfreq or attribute mapping"),
            channel_labels=Field.unknown("HDF5 requires explicit channel_labels"),
            channel_units=Field.unknown("HDF5 requires explicit units"),
            raw_metadata={"groups": sorted(groups), "attributes": attrs, "datasets": sorted(inventory.keys())},
            provenance=ProvenanceRecord(
                source_id=Path(path).name,
                source_path=path,
                source_sha256=checksum,
                component=self.reader_id,
            ),
        )
