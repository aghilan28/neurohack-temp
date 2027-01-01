"""General-purpose bounded MATLAB (v5 / v7.3) and HDF5 structural interpreter."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Optional

import h5py
import numpy as np
from pydantic import BaseModel, ConfigDict, Field as PydField
from scipy.io import loadmat
from scipy.io.matlab import mat_struct

from .exceptions import InterpretationError, MalformedDatasetError, UnsafeDatasetError


class InterpreterLimits(BaseModel):
    """Safety and resource limits for bounded MATLAB/HDF5 traversal."""

    model_config = ConfigDict(frozen=True)

    max_depth: int = PydField(default=8, ge=1)
    max_nodes: int = PydField(default=512, ge=1)
    max_references: int = PydField(default=256, ge=1)
    max_array_bytes: int = PydField(default=512 * 1024 * 1024, ge=1024)
    max_total_bytes: int = PydField(default=1024 * 1024 * 1024, ge=1024)


@dataclass
class _TraversalState:
    nodes_visited: int = 0
    refs_followed: int = 0
    total_bytes: int = 0
    active_h5_ids: set[Any] = field(default_factory=set)

    def step_bytes(self, nbytes: int, limits: InterpreterLimits, path: str, file_path: str) -> None:
        self.total_bytes += int(nbytes)
        if self.total_bytes > limits.max_total_bytes:
            raise InterpretationError(
                f"Exceeded max_total_bytes ({limits.max_total_bytes}) at {path!r}",
                context={"file": file_path, "path": path, "total_bytes": self.total_bytes},
            )

    def step_node(self, limits: InterpreterLimits, path: str, file_path: str) -> None:
        self.nodes_visited += 1
        if self.nodes_visited > limits.max_nodes:
            raise InterpretationError(
                f"Exceeded max_nodes ({limits.max_nodes}) while traversing {path!r}",
                context={"file": file_path, "path": path, "max_nodes": limits.max_nodes},
            )

    def step_ref(self, limits: InterpreterLimits, path: str, file_path: str) -> None:
        self.refs_followed += 1
        if self.refs_followed > limits.max_references:
            raise InterpretationError(
                f"Exceeded max_references ({limits.max_references}) while traversing {path!r}",
                context={"file": file_path, "path": path, "max_references": limits.max_references},
            )


_DYNAMIC_TRIAL_RE = re.compile(r"^(.*?)(\d+)$")


def _is_hdf5_file(path: str | Path) -> bool:
    with open(path, "rb") as fh:
        return fh.read(8) == b"\x89HDF\r\n\x1a\n"


def decode_matlab_text(val: Any) -> Any:
    """Decode MATLAB v5/v7.3 char arrays, bytes, and string arrays without fabricating values."""
    if isinstance(val, (bytes, bytearray, np.bytes_)):
        return bytes(val).decode("utf-8", errors="replace")
    if isinstance(val, str):
        return val
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return ""
        if val.dtype.kind == "S":
            if val.ndim <= 1:
                return [bytes(x).decode("utf-8", errors="replace") for x in val.reshape(-1)] if val.size > 1 else bytes(val.reshape(-1)[0]).decode("utf-8", errors="replace")
            return ["".join(bytes(c).decode("utf-8", errors="replace") for c in row).rstrip() for row in val]
        if val.dtype.kind == "U":
            if val.ndim == 2:
                return ["".join(row).rstrip() for row in val] if val.shape[0] > 1 else "".join(val[0]).rstrip()
            if val.ndim <= 1 and val.size == 1:
                return str(val.reshape(-1)[0]).rstrip()
            return [str(x).rstrip() for x in val.reshape(-1)]
        if np.issubdtype(val.dtype, np.integer):
            # MATLAB v7.3 stores char strings as uint16 codepoints
            return "".join(chr(int(c)) for c in val.reshape(-1, order="F") if int(c) != 0)
    return val


def discover_dynamic_trial_fields(fields: list[str] | tuple[str, ...], prefix: str = "trial") -> tuple[str, ...]:
    """Discover and numerically sort dynamic trial fields (e.g. trial1..trial10)."""
    matched: list[tuple[int, str]] = []
    norm_prefix = prefix.lower()
    for f in fields:
        if not f.lower().startswith(norm_prefix):
            continue
        m = _DYNAMIC_TRIAL_RE.match(f)
        if m and m.group(1).lower() == norm_prefix:
            matched.append((int(m.group(2)), f))
        elif f.lower() == norm_prefix:
            matched.append((-1, f))
    matched.sort(key=lambda item: (item[0], item[1]))
    return tuple(name for _, name in matched)


class MatInterpreter:
    """Safe, bounded read-only interpreter for MAT v5, MAT v7.3, and HDF5 structures."""

    def __init__(self, limits: Optional[InterpreterLimits] = None) -> None:
        self.limits = limits or InterpreterLimits()

    def resolve_path(
        self,
        source: str | Path,
        dotted_path: str,
        *,
        limits: Optional[InterpreterLimits] = None,
    ) -> Any:
        """Traverse a dotted path (e.g. ``data.EEG.trials`` or ``Data[0].EEG``) safely."""
        lim = limits or self.limits
        fpath = str(source)
        if not Path(fpath).exists():
            raise MalformedDatasetError(f"MATLAB/HDF5 file not found: {fpath}", context={"file": fpath})
        if not dotted_path or not dotted_path.strip():
            raise InterpretationError("dotted_path must be non-empty", context={"file": fpath})

        parts = [p.strip() for p in dotted_path.split(".") if p.strip()]
        state = _TraversalState()

        if _is_hdf5_file(fpath):
            try:
                with h5py.File(fpath, "r") as hf:
                    return self._resolve_h5_path(hf, parts, lim, state, fpath)
            except (InterpretationError, MalformedDatasetError, UnsafeDatasetError):
                raise
            except Exception as exc:
                raise MalformedDatasetError(
                    f"Failed to interpret HDF5/MAT v7.3 {fpath} at {dotted_path!r}: {exc}",
                    context={"file": fpath, "path": dotted_path},
                ) from exc
        else:
            try:
                mat_dict = loadmat(fpath, struct_as_record=False, squeeze_me=False)
            except Exception as exc:
                raise MalformedDatasetError(
                    f"Failed to load MAT v5 {fpath}: {exc}",
                    context={"file": fpath, "path": dotted_path},
                ) from exc
            clean_root = {k: v for k, v in mat_dict.items() if not k.startswith("__")}
            return self._resolve_v5_path(clean_root, parts, lim, state, fpath, dotted_path)

    def _resolve_v5_path(
        self,
        root: dict[str, Any],
        parts: list[str],
        limits: InterpreterLimits,
        state: _TraversalState,
        fpath: str,
        full_path: str,
    ) -> Any:
        if len(parts) > limits.max_depth:
            raise InterpretationError(
                f"Path depth {len(parts)} exceeds max_depth={limits.max_depth}",
                context={"file": fpath, "path": full_path},
            )
        cur: Any = root
        traversed: list[str] = []
        for part in parts:
            state.step_node(limits, ".".join(traversed) or "<root>", fpath)
            m = re.match(r"^([^\[\]]+)(?:\[(\d+)\])?$", part)
            if not m:
                raise InterpretationError(f"Invalid path segment {part!r}", context={"file": fpath, "path": full_path})
            key, idx_str = m.group(1), m.group(2)
            traversed.append(part)

            if isinstance(cur, dict):
                if key not in cur:
                    raise InterpretationError(
                        f"Missing MATLAB field {key!r} at {'.'.join(traversed)}",
                        context={"file": fpath, "path": ".".join(traversed), "available": sorted(cur.keys())},
                    )
                cur = cur[key]
            elif isinstance(cur, mat_struct):
                if not hasattr(cur, key):
                    raise InterpretationError(
                        f"Missing MATLAB struct field {key!r} at {'.'.join(traversed)}",
                        context={"file": fpath, "path": ".".join(traversed), "available": list(cur._fieldnames)},
                    )
                cur = getattr(cur, key)
            elif isinstance(cur, np.ndarray) and cur.dtype == object and cur.size == 1:
                inner = cur.reshape(-1)[0]
                if isinstance(inner, mat_struct) and hasattr(inner, key):
                    cur = getattr(inner, key)
                else:
                    raise InterpretationError(
                        f"Field {key!r} not found in struct wrapper at {'.'.join(traversed)}",
                        context={"file": fpath, "path": ".".join(traversed)},
                    )
            else:
                raise InterpretationError(
                    f"Cannot traverse field {key!r} on {type(cur).__name__} at {'.'.join(traversed)}",
                    context={"file": fpath, "path": ".".join(traversed)},
                )

            # Unwrap 1x1 object/struct wrappers when indexing or continuing
            if idx_str is not None:
                idx = int(idx_str)
                if isinstance(cur, np.ndarray):
                    flat = cur.reshape(-1, order="F")
                    if idx < 0 or idx >= flat.size:
                        raise InterpretationError(
                            f"Index [{idx}] out of range (size={flat.size}) at {'.'.join(traversed)}",
                            context={"file": fpath, "path": ".".join(traversed)},
                        )
                    cur = flat[idx]
                else:
                    raise InterpretationError(
                        f"Cannot index non-array {type(cur).__name__} at {'.'.join(traversed)}",
                        context={"file": fpath, "path": ".".join(traversed)},
                    )

        return self._materialize_v5_value(cur, limits, state, fpath, full_path, depth=len(parts))

    def _materialize_v5_value(
        self,
        val: Any,
        limits: InterpreterLimits,
        state: _TraversalState,
        fpath: str,
        cur_path: str,
        *,
        depth: int,
    ) -> Any:
        if depth > limits.max_depth:
            raise InterpretationError(
                f"Exceeded max_depth ({limits.max_depth}) at {cur_path!r}",
                context={"file": fpath, "path": cur_path},
            )
        state.step_node(limits, cur_path, fpath)

        if isinstance(val, mat_struct):
            return {
                fn: self._materialize_v5_value(getattr(val, fn), limits, state, fpath, f"{cur_path}.{fn}", depth=depth + 1)
                for fn in val._fieldnames
            }
        if isinstance(val, np.ndarray):
            if val.nbytes > limits.max_array_bytes:
                raise InterpretationError(
                    f"Array at {cur_path!r} ({val.nbytes} bytes) exceeds max_array_bytes ({limits.max_array_bytes})",
                    context={"file": fpath, "path": cur_path, "nbytes": int(val.nbytes)},
                )
            state.step_bytes(val.nbytes, limits, cur_path, fpath)
            if val.dtype == object:
                flat = val.reshape(-1, order="F")
                if flat.size == 1 and isinstance(flat[0], mat_struct):
                    return self._materialize_v5_value(flat[0], limits, state, fpath, cur_path, depth=depth)
                return [
                    self._materialize_v5_value(item, limits, state, fpath, f"{cur_path}[{i}]", depth=depth + 1)
                    for i, item in enumerate(flat)
                ]
            if val.dtype.kind in {"S", "U"}:
                return decode_matlab_text(val)
            if np.issubdtype(val.dtype, np.number) or val.dtype.kind == "b":
                return np.array(val, copy=True)
            raise InterpretationError(
                f"Unsupported numpy dtype {val.dtype} at {cur_path!r}",
                context={"file": fpath, "path": cur_path},
            )
        if isinstance(val, (int, float, bool, str, bytes, np.generic)):
            return decode_matlab_text(val) if isinstance(val, bytes) else val
        raise InterpretationError(
            f"Unsupported MATLAB v5 object {type(val).__name__} at {cur_path!r}",
            context={"file": fpath, "path": cur_path},
        )

    def _resolve_h5_path(
        self,
        hf: h5py.File,
        parts: list[str],
        limits: InterpreterLimits,
        state: _TraversalState,
        fpath: str,
    ) -> Any:
        if len(parts) > limits.max_depth:
            raise InterpretationError(
                f"Path depth {len(parts)} exceeds max_depth={limits.max_depth}",
                context={"file": fpath, "path": ".".join(parts)},
            )
        cur: Any = hf
        traversed: list[str] = []
        for part in parts:
            state.step_node(limits, ".".join(traversed) or "<root>", fpath)
            m = re.match(r"^([^\[\]]+)(?:\[(\d+)\])?$", part)
            if not m:
                raise InterpretationError(f"Invalid path segment {part!r}", context={"file": fpath, "path": ".".join(parts)})
            key, idx_str = m.group(1), m.group(2)
            traversed.append(part)
            if not isinstance(cur, h5py.Group) or key not in cur:
                avail = sorted(cur.keys()) if isinstance(cur, h5py.Group) else []
                raise InterpretationError(
                    f"Missing HDF5 group/dataset {key!r} at {'.'.join(traversed)}",
                    context={"file": fpath, "path": ".".join(traversed), "available": avail},
                )
            cur = cur[key]
            if idx_str is not None:
                if not isinstance(cur, h5py.Dataset):
                    raise InterpretationError(
                        f"Cannot index non-dataset HDF5 object at {'.'.join(traversed)}",
                        context={"file": fpath, "path": ".".join(traversed)},
                    )
                arr = np.asarray(cur)
                flat = arr.reshape(-1, order="F")
                idx = int(idx_str)
                if idx < 0 or idx >= flat.size:
                    raise InterpretationError(
                        f"HDF5 index [{idx}] out of range at {'.'.join(traversed)}",
                        context={"file": fpath, "path": ".".join(traversed)},
                    )
                elem = flat[idx]
                if isinstance(elem, h5py.Reference):
                    cur = self._deref_h5(hf, elem, limits, state, fpath, ".".join(traversed))
                else:
                    return elem

        return self._materialize_h5_node(hf, cur, limits, state, fpath, ".".join(parts), depth=len(parts))

    def _deref_h5(
        self,
        hf: h5py.File,
        ref: h5py.Reference,
        limits: InterpreterLimits,
        state: _TraversalState,
        fpath: str,
        cur_path: str,
    ) -> Any:
        state.step_ref(limits, cur_path, fpath)
        if not ref:
            raise InterpretationError(
                f"Null HDF5 object reference encountered at {cur_path!r}",
                context={"file": fpath, "path": cur_path, "reason": "null_reference"},
            )
        try:
            target = hf[ref]
        except Exception as exc:
            raise MalformedDatasetError(
                f"Broken or invalid HDF5 reference at {cur_path!r}: {exc}",
                context={"file": fpath, "path": cur_path, "reason": "invalid_reference"},
            ) from exc
        obj_id = getattr(target.id, "id", id(target))
        if obj_id in state.active_h5_ids:
            raise InterpretationError(
                f"Cyclic HDF5 reference detected at {cur_path!r}",
                context={"file": fpath, "path": cur_path, "reason": "cyclic_reference"},
            )
        return target

    def _materialize_h5_node(
        self,
        hf: h5py.File,
        node: Any,
        limits: InterpreterLimits,
        state: _TraversalState,
        fpath: str,
        cur_path: str,
        *,
        depth: int,
    ) -> Any:
        if depth > limits.max_depth:
            raise InterpretationError(
                f"Exceeded max_depth ({limits.max_depth}) at {cur_path!r}",
                context={"file": fpath, "path": cur_path},
            )
        state.step_node(limits, cur_path, fpath)

        if isinstance(node, h5py.Group):
            obj_id = getattr(node.id, "id", id(node))
            state.active_h5_ids.add(obj_id)
            try:
                return {
                    k: self._materialize_h5_node(hf, node[k], limits, state, fpath, f"{cur_path}.{k}", depth=depth + 1)
                    for k in sorted(node.keys())
                }
            finally:
                state.active_h5_ids.discard(obj_id)

        if isinstance(node, h5py.Dataset):
            if node.nbytes > limits.max_array_bytes:
                raise InterpretationError(
                    f"HDF5 dataset at {cur_path!r} ({node.nbytes} bytes) exceeds max_array_bytes ({limits.max_array_bytes})",
                    context={"file": fpath, "path": cur_path, "nbytes": int(node.nbytes)},
                )
            state.step_bytes(node.nbytes, limits, cur_path, fpath)
            arr = np.asarray(node)
            if h5py.check_ref_dtype(node.dtype) is not None or (
                arr.dtype == object and arr.size > 0 and isinstance(arr.reshape(-1)[0], h5py.Reference)
            ):
                flat = arr.reshape(-1, order="F")
                out: list[Any] = []
                for i, ref in enumerate(flat):
                    if not isinstance(ref, h5py.Reference):
                        raise MalformedDatasetError(
                            f"Expected HDF5 Reference at {cur_path}[{i}]",
                            context={"file": fpath, "path": f"{cur_path}[{i}]"},
                        )
                    target = self._deref_h5(hf, ref, limits, state, fpath, f"{cur_path}[{i}]")
                    t_id = getattr(target.id, "id", id(target))
                    state.active_h5_ids.add(t_id)
                    try:
                        out.append(
                            self._materialize_h5_node(hf, target, limits, state, fpath, f"{cur_path}[{i}]", depth=depth + 1)
                        )
                    finally:
                        state.active_h5_ids.discard(t_id)
                return out

            # MATLAB v7.3 char array
            if node.attrs.get("MATLAB_class") == b"char":
                return decode_matlab_text(arr)
            if arr.dtype.kind in {"S", "U"} or h5py.check_string_dtype(node.dtype) is not None:
                return decode_matlab_text(arr)
            if np.issubdtype(arr.dtype, np.number) or arr.dtype.kind == "b":
                return np.array(arr, copy=True)
            raise InterpretationError(
                f"Unsupported HDF5 dataset dtype {node.dtype} at {cur_path!r}",
                context={"file": fpath, "path": cur_path},
            )

        raise InterpretationError(
            f"Unsupported HDF5 node {type(node).__name__} at {cur_path!r}",
            context={"file": fpath, "path": cur_path},
        )
