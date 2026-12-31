"""Raw EEG tensor preparation for deep-learning architectures (Path C)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict

from emolab.contracts import EEGDataset, RepresentationType, SampleRef

from .exceptions import TensorPreparationError


class TensorConfig(BaseModel):
    model_config = ConfigDict(frozen=True)

    axis_order: tuple[str, ...] = ("trials", "channels", "time")  # or ("trials", "channels", "time", "depth")
    dtype: str = "float32"  # float32 | float64


@dataclass(frozen=True)
class TensorResult:
    tensor: np.ndarray
    axis_order: tuple[str, ...]
    channel_names: tuple[str, ...]
    sampling_frequency: Optional[float]
    duration_seconds: float
    dtype: str
    samples: tuple[SampleRef, ...]
    labels: Optional[np.ndarray]
    dataset_id: str


class TensorPreparer:
    """Prepares explicitly shaped raw EEG tensors without training any DL model."""

    def prepare(
        self,
        dataset: EEGDataset,
        config: Optional[TensorConfig] = None,
    ) -> TensorResult:
        if dataset.representation_type not in (RepresentationType.EPOCHED_EEG, RepresentationType.CONTINUOUS_EEG):
            raise TensorPreparationError(
                f"Tensor preparation requires continuous_eeg or epoched_eeg, got {dataset.representation_type.value}"
            )
        if dataset.sampling_frequency.value is None:
            raise TensorPreparationError("Tensor preparation requires known/declared sampling_frequency")

        cfg = config or TensorConfig()
        if cfg.dtype not in {"float32", "float64"}:
            raise TensorPreparationError(f"Unsupported tensor dtype: {cfg.dtype!r}")

        arr = np.asarray(dataset.data, dtype=np.dtype(cfg.dtype))
        if dataset.representation_type == RepresentationType.CONTINUOUS_EEG:
            arr = arr[None, :, :]  # (1, C, T)

        _, n_ch, n_t = arr.shape
        if cfg.axis_order == ("trials", "channels", "time"):
            tensor = arr
        elif cfg.axis_order == ("trials", "time", "channels"):
            tensor = np.transpose(arr, (0, 2, 1))
        elif cfg.axis_order == ("trials", "channels", "time", "depth"):
            tensor = arr[:, :, :, None]
        elif cfg.axis_order == ("trials", "depth", "channels", "time"):
            tensor = arr[:, None, :, :]
        else:
            raise TensorPreparationError(f"Unsupported axis_order: {cfg.axis_order}")

        ch_names = (
            tuple(ch.original_label for ch in dataset.channels)
            if dataset.channels and len(dataset.channels) == n_ch
            else tuple(f"ch{i}" for i in range(n_ch))
        )
        sfreq = float(dataset.sampling_frequency.value)
        return TensorResult(
            tensor=np.ascontiguousarray(tensor),
            axis_order=cfg.axis_order,
            channel_names=ch_names,
            sampling_frequency=sfreq,
            duration_seconds=n_t / sfreq,
            dtype=cfg.dtype,
            samples=dataset.samples,
            labels=dataset.labels,
            dataset_id=dataset.identity.dataset_id,
        )
