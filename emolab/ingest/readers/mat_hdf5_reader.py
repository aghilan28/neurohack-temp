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


def _decode_scalar_or_bytes(val: Any) -> str:
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8", errors="replace")
    if isinstance(val, np.ndarray):
        if val.dtype.kind in {"S"}:
            return b"".join(val.reshape(-1)).decode("utf-8", errors="replace")
        if val.dtype.kind in {"U"}:
            return "".join(str(x) for x in val.reshape(-1))
        if np.issubdtype(val.dtype, np.integer) and val.size > 0:
            # MATLAB v7.3 char array stored as uint16/uint8 codepoints
            return "".join(chr(int(c)) for c in val.reshape(-1, order="F") if int(c) != 0)
    return str(val)


def _decode_hdf5_dataset(ds: h5py.Dataset, hf: h5py.File) -> Optional[np.ndarray]:
    """Decode numeric, fixed-bytes, vlen-UTF8, or MATLAB v7.3 cell-string HDF5 datasets."""
    arr = np.asarray(ds)
    if np.issubdtype(arr.dtype, np.number) or arr.dtype.kind == "b":
        return arr
    if arr.dtype.kind == "U":
        return arr
    if arr.dtype.kind == "S":
        decoded = [bytes(x).decode("utf-8", errors="replace") for x in arr.reshape(-1)]
        return np.array(decoded, dtype=str).reshape(arr.shape)
    str_dtype = h5py.check_string_dtype(ds.dtype)
    if str_dtype is not None or arr.dtype == object:
        flat = arr.reshape(-1, order="F")
        if flat.size > 0 and isinstance(flat[0], h5py.Reference):
            items: list[str] = []
            for ref in flat:
                if not ref:
                    items.append("")
                    continue
                target = hf[ref]
                items.append(_decode_scalar_or_bytes(np.asarray(target)))
            return np.array(items, dtype=str)
        items = [_decode_scalar_or_bytes(x) for x in arr.reshape(-1)]
        return np.array(items, dtype=str).reshape(arr.shape)
    return None


def _decode_mat_v5_array(val: Any) -> Optional[np.ndarray]:
    """Decode numeric, char matrix, bytes, or cell-string arrays from scipy.io.loadmat."""
    if not isinstance(val, np.ndarray):
        return None
    if np.issubdtype(val.dtype, np.number) or val.dtype.kind == "b":
        return val
    if val.dtype.kind == "S":
        decoded = [bytes(x).decode("utf-8", errors="replace") for x in val.reshape(-1)]
        return np.array(decoded, dtype=str).reshape(val.shape)
    if val.dtype.kind == "U":
        if val.ndim == 2:
            return np.array(["".join(row).rstrip() for row in val], dtype=str)
        return val
    if val.dtype == object:
        flat = val.reshape(-1, order="F")
        items = [_decode_scalar_or_bytes(x) for x in flat]
        return np.array(items, dtype=str)
    return None


def _decode_hdf5_attr(val: Any) -> Any:
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8", errors="replace")
    if isinstance(val, np.ndarray):
        if val.dtype.kind == "S":
            return [bytes(x).decode("utf-8", errors="replace") for x in val.reshape(-1)]
        return val.tolist()
    if isinstance(val, np.generic):
        return val.item()
    return str(val) if not isinstance(val, (int, float, bool, str)) else val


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
        skipped: list[str] = []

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
                            decoded = _decode_hdf5_dataset(hf[k], hf)
                            if decoded is not None:
                                named_arrays[k] = decoded
                            else:
                                skipped.append(k)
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
                        decoded = _decode_mat_v5_array(mat_dict[k])
                        if decoded is not None:
                            named_arrays[k] = decoded
                        else:
                            skipped.append(k)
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
            raw_metadata={
                "backend": backend,
                "variables": sorted(inventory.keys()),
                "selected_key": var_key,
                "skipped_datasets": sorted(skipped),
            },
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
        skipped: list[str] = []

        try:
            with h5py.File(path, "r") as hf:
                attrs = {str(k): _decode_hdf5_attr(v) for k, v in hf.attrs.items()}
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
                        decoded = _decode_hdf5_dataset(hf[k], hf)
                        if decoded is not None:
                            named_arrays[k] = decoded
                        else:
                            skipped.append(k)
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
            raw_metadata={
                "groups": sorted(groups),
                "attributes": attrs,
                "datasets": sorted(inventory.keys()),
                "skipped_datasets": sorted(skipped),
            },
            provenance=ProvenanceRecord(
                source_id=Path(path).name,
                source_path=path,
                source_sha256=checksum,
                component=self.reader_id,
            ),
        )
