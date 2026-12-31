"""Deep-learning EEG architectures (EEGNet, ShallowConvNet, DeepConvNet) gated on PyTorch."""

from __future__ import annotations

import inspect
from typing import Any, Optional

import numpy as np

from .base import BaseEmotionModel, ModelSpec
from .dl_contracts import TORCH_AVAILABLE, DLTrainingConfig, validate_dl_tensor_and_labels
from .exceptions import ModelNotFittedError, ModelUnavailableError, ModelValidationError

if TORCH_AVAILABLE:
    import torch
    import torch.nn as nn

    class EEGNetModule(nn.Module):
        """Configurable EEGNet (Lawhern et al., 2018) for (N, 1, C, T) EEG tensors."""

        def __init__(
            self,
            n_channels: int,
            n_timepoints: int,
            n_classes: int,
            *,
            f1: int = 8,
            d: int = 2,
            f2: int = 16,
            kernel_length: int = 64,
            dropout: float = 0.25,
        ) -> None:
            super().__init__()
            kl = min(kernel_length, max(3, n_timepoints // 2))
            self.temporal = nn.Sequential(
                nn.Conv2d(1, f1, (1, kl), padding=(0, kl // 2), bias=False),
                nn.BatchNorm2d(f1),
            )
            self.spatial = nn.Sequential(
                nn.Conv2d(f1, f1 * d, (n_channels, 1), groups=f1, bias=False),
                nn.BatchNorm2d(f1 * d),
                nn.ELU(),
                nn.AvgPool2d((1, 4)),
                nn.Dropout(dropout),
            )
            self.separable = nn.Sequential(
                nn.Conv2d(f1 * d, f1 * d, (1, 16), padding=(0, 8), groups=f1 * d, bias=False),
                nn.Conv2d(f1 * d, f2, (1, 1), bias=False),
                nn.BatchNorm2d(f2),
                nn.ELU(),
                nn.AvgPool2d((1, 8)),
                nn.Dropout(dropout),
            )
            with torch.no_grad():
                dummy = torch.zeros(1, 1, n_channels, n_timepoints)
                feat_dim = self._forward_features(dummy).shape[1]
            self.classifier = nn.Linear(feat_dim, n_classes)

        def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.temporal(x)
            x = self.spatial(x)
            x = self.separable(x)
            return torch.flatten(x, start_dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(self._forward_features(x))

    class ShallowConvNetModule(nn.Module):
        """ShallowFBCSPNet-style temporal + spatial CNN for (N, 1, C, T) tensors."""

        def __init__(self, n_channels: int, n_timepoints: int, n_classes: int, *, n_filters: int = 20, dropout: float = 0.25) -> None:
            super().__init__()
            kl = min(25, max(3, n_timepoints // 4))
            self.conv_time = nn.Conv2d(1, n_filters, (1, kl), bias=False)
            self.conv_spat = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
            self.bn = nn.BatchNorm2d(n_filters)
            self.pool = nn.AvgPool2d((1, max(2, min(15, n_timepoints // 8))))
            self.drop = nn.Dropout(dropout)
            with torch.no_grad():
                dummy = torch.zeros(1, 1, n_channels, n_timepoints)
                feat_dim = self._forward_features(dummy).shape[1]
            self.classifier = nn.Linear(feat_dim, n_classes)

        def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv_time(x)
            x = self.conv_spat(x)
            x = self.bn(x)
            x = torch.square(x)
            x = self.pool(x)
            x = torch.log(torch.clamp(x, min=1e-6))
            x = self.drop(x)
            return torch.flatten(x, start_dim=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.classifier(self._forward_features(x))

    class DeepConvNetModule(nn.Module):
        """DeepConvNet-style multi-block CNN for (N, 1, C, T) tensors."""

        def __init__(self, n_channels: int, n_timepoints: int, n_classes: int, *, dropout: float = 0.25) -> None:
            super().__init__()
            kl = min(10, max(3, n_timepoints // 8))
            self.block1 = nn.Sequential(
                nn.Conv2d(1, 25, (1, kl)),
                nn.Conv2d(25, 25, (n_channels, 1), bias=False),
                nn.BatchNorm2d(25),
                nn.ELU(),
                nn.MaxPool2d((1, 2)),
                nn.Dropout(dropout),
            )
            self.block2 = nn.Sequential(
                nn.Conv2d(25, 50, (1, min(5, max(2, n_timepoints // 16))), bias=False),
                nn.BatchNorm2d(50),
                nn.ELU(),
                nn.MaxPool2d((1, 2)),
                nn.Dropout(dropout),
            )
            with torch.no_grad():
                dummy = torch.zeros(1, 1, n_channels, n_timepoints)
                feat_dim = torch.flatten(self.block2(self.block1(dummy)), start_dim=1).shape[1]
            self.classifier = nn.Linear(feat_dim, n_classes)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.block2(self.block1(x))
            return self.classifier(torch.flatten(x, start_dim=1))


class _BaseTorchModel(BaseEmotionModel):
    """Base wrapper enforcing TORCH_AVAILABLE and tensor shape validation."""

    _module_cls: Any = None

    def __init__(self, **params: Any) -> None:
        if not TORCH_AVAILABLE:
            raise ModelUnavailableError(
                f"PyTorch ('torch') is required for {self.spec.model_id} but is not installed in .venv",
                context={"model_id": self.spec.model_id, "required_packages": ["torch"]},
            )
        super().__init__(**params)
        self._module: Optional[Any] = None
        self._n_channels: Optional[int] = None
        self._n_timepoints: Optional[int] = None
        self._label_to_idx: dict[Any, int] = {}
        self._idx_to_label: tuple[Any, ...] = ()

    def init_module(self, X: np.ndarray, y: np.ndarray) -> None:
        """Validate tensor/labels, build contiguous 0..K-1 label map, and initialize module (not yet fitted)."""
        _, n_ch, n_t = validate_dl_tensor_and_labels(X, y)
        classes = np.unique(y)
        self._classes = classes
        self._idx_to_label = tuple(classes.tolist())
        self._label_to_idx = {lbl: idx for idx, lbl in enumerate(self._idx_to_label)}
        self._n_channels = n_ch
        self._n_timepoints = n_t
        sig = inspect.signature(self._module_cls.__init__)
        allowed_arch = set(sig.parameters.keys()) - {"self", "n_channels", "n_timepoints", "n_classes"}
        allowed_trainer = set(DLTrainingConfig.model_fields.keys()) | {"max_train_seconds", "probability"}
        unknown = sorted(k for k in self._params if k not in allowed_arch and k not in allowed_trainer)
        if unknown:
            raise ModelValidationError(
                f"Unknown parameters for {self.spec.model_id}: {unknown}",
                context={"model_id": self.spec.model_id, "unknown_params": unknown},
            )
        arch_params = {k: v for k, v in self._params.items() if k in allowed_arch}
        self._module = self._module_cls(n_ch, n_t, len(classes), **arch_params)
        self._fitted = False

    def encode_labels(self, y: np.ndarray) -> np.ndarray:
        if not self._label_to_idx:
            raise ModelNotFittedError(f"{self.spec.model_id} label mapping is not initialized")
        encoded = []
        for val in y.tolist():
            if val not in self._label_to_idx:
                raise ModelValidationError(f"Unknown label {val!r} not in training classes {self._idx_to_label}")
            encoded.append(self._label_to_idx[val])
        return np.asarray(encoded, dtype=np.int64)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 10,
        lr: float = 1e-3,
        batch_size: int = 16,
        seed: int = 42,
        device: str = "cpu",
        shuffle: bool = True,
    ) -> "_BaseTorchModel":
        """Perform genuine PyTorch optimization on (X, y); only marks fitted after training succeeds."""
        if device == "cuda" and not torch.cuda.is_available():
            raise ModelValidationError("device='cuda' requested but CUDA is not available")
        dev = torch.device("cuda" if (device in {"cuda", "auto"} and torch.cuda.is_available()) else "cpu")
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        self.init_module(X, y)
        y_enc = self.encode_labels(y)
        arr = X[:, None, :, :] if X.ndim == 3 else np.transpose(X, (0, 3, 1, 2))
        self._module = self._module.to(dev)
        opt = torch.optim.AdamW(self._module.parameters(), lr=lr)
        crit = nn.CrossEntropyLoss()
        self._module.train()
        n = arr.shape[0]
        for _ in range(epochs):
            order = rng.permutation(n) if shuffle else np.arange(n)
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                xb = torch.from_numpy(np.ascontiguousarray(arr[idx], dtype=np.float32)).to(dev)
                yb = torch.from_numpy(y_enc[idx]).to(dev)
                opt.zero_grad()
                loss = crit(self._module(xb), yb)
                loss.backward()
                opt.step()
        self._module = self._module.cpu()
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.asarray(self._classes[np.argmax(probs, axis=1)])

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 256, device: str = "cpu") -> np.ndarray:
        if not self._fitted or self._module is None:
            raise ModelNotFittedError(f"{self.spec.model_id} is not fitted")
        if X.shape[0] == 0:
            raise ModelValidationError("Cannot predict on empty input array")
        validate_dl_tensor_and_labels(X, expected_channels=self._n_channels, expected_timepoints=self._n_timepoints)
        if device == "cuda" and not torch.cuda.is_available():
            raise ModelValidationError("device='cuda' requested but CUDA is not available")
        dev = torch.device("cuda" if (device in {"cuda", "auto"} and torch.cuda.is_available()) else "cpu")
        arr = X[:, None, :, :] if X.ndim == 3 else np.transpose(X, (0, 3, 1, 2))
        self._module = self._module.to(dev)
        self._module.eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, arr.shape[0], batch_size):
                t = torch.from_numpy(np.ascontiguousarray(arr[start : start + batch_size], dtype=np.float32)).to(dev)
                logits = self._module(t)
                chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
        self._module = self._module.cpu()
        return np.asarray(np.concatenate(chunks, axis=0), dtype=np.float64)


class EEGNetModel(_BaseTorchModel):
    spec = ModelSpec(
        model_id="L7_EEGNET",
        family="deep_learning",
        required_representation="tensor",
        supports_proba=True,
        required_packages=("torch",),
        available=TORCH_AVAILABLE,
        description="EEGNet CNN for raw EEG tensors (requires torch)",
    )
    _module_cls = EEGNetModule if TORCH_AVAILABLE else None


class ShallowConvNetModel(_BaseTorchModel):
    spec = ModelSpec(
        model_id="L7_SHALLOW_CONVNET",
        family="deep_learning",
        required_representation="tensor",
        supports_proba=True,
        required_packages=("torch",),
        available=TORCH_AVAILABLE,
        description="ShallowConvNet CNN for raw EEG tensors (requires torch)",
    )
    _module_cls = ShallowConvNetModule if TORCH_AVAILABLE else None


class DeepConvNetModel(_BaseTorchModel):
    spec = ModelSpec(
        model_id="L7_DEEP_CONVNET",
        family="deep_learning",
        required_representation="tensor",
        supports_proba=True,
        required_packages=("torch",),
        available=TORCH_AVAILABLE,
        description="DeepConvNet CNN for raw EEG tensors (requires torch)",
    )
    _module_cls = DeepConvNetModule if TORCH_AVAILABLE else None
