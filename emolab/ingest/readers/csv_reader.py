"""CSV/TSV tabular reader via pandas."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pandas as pd

from foundation.provenance.provenance import sha256_of_file

from emolab.contracts import Field, ProvenanceRecord

from ..exceptions import ReaderExecutionError
from ..payload import RawPayload
from .base import BaseReader, detect_file_format


class CsvReader(BaseReader):
    """Reads CSV/TSV tabular feature, metadata, or signal tables."""

    reader_id = "pandas_csv"
    supported_formats = ("CSV",)

    def can_read(self, source: str | Path) -> bool:
        return detect_file_format(source).detected_format == "CSV"

    def inspect(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        opts = dict(options or {})
        opts.setdefault("nrows", 100)
        return self._load(source, opts, is_partial=True)

    def read(self, source: str | Path, options: Optional[dict[str, Any]] = None) -> RawPayload:
        return self._load(source, dict(options or {}), is_partial=False)

    def _load(self, source: str | Path, opts: dict[str, Any], *, is_partial: bool) -> RawPayload:
        path = str(source)
        sep = opts.get("sep")
        if sep is None:
            sep = "\t" if Path(path).suffix.lower() == ".tsv" else ","
        nrows = opts.get("nrows")
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                first_line = fh.readline()
            if first_line:
                raw_headers = [h.strip().strip('"').strip("'") for h in first_line.rstrip("\r\n").split(sep)]
                if len(set(raw_headers)) != len(raw_headers):
                    raise ReaderExecutionError(
                        f"Duplicate CSV column headers after stripping whitespace in {path}: {raw_headers}",
                        context={"path": path, "columns": raw_headers},
                    )
            df = pd.read_csv(path, sep=sep, nrows=nrows, skipinitialspace=True)
        except ReaderExecutionError:
            raise
        except Exception as exc:
            raise ReaderExecutionError(f"Failed to parse CSV {path}: {exc}", context={"path": path}) from exc

        stripped_cols = [str(c).strip() for c in df.columns]
        if len(set(stripped_cols)) != len(stripped_cols):
            raise ReaderExecutionError(
                f"Duplicate CSV column headers after stripping whitespace in {path}: {stripped_cols}",
                context={"path": path, "columns": stripped_cols},
            )
        df.columns = stripped_cols

        numeric_cols = tuple(str(c) for c in df.select_dtypes(include="number").columns)
        non_numeric_cols = tuple(str(c) for c in df.columns if str(c) not in set(numeric_cols))
        missing_counts = {str(c): int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}

        checksum = sha256_of_file(path)
        return RawPayload(
            source_path=path,
            physical_format="CSV",
            reader_id=self.reader_id,
            checksum_sha256=checksum,
            tabular_data=df,
            column_names=tuple(str(c) for c in df.columns),
            sampling_frequency=Field.unknown("CSV has no implicit sampling frequency"),
            channel_labels=Field.unknown("CSV columns are not assumed to be EEG channels"),
            channel_units=Field.unknown("CSV has no implicit units"),
            raw_metadata={
                "n_rows": int(len(df)),
                "is_partial_inspect": is_partial,
                "numeric_columns": numeric_cols,
                "non_numeric_columns": non_numeric_cols,
                "missing_counts": missing_counts,
                "sep": sep,
            },
            provenance=ProvenanceRecord(
                source_id=Path(path).name,
                source_path=path,
                source_sha256=checksum,
                component=self.reader_id,
            ),
        )
