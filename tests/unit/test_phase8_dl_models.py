"""Phase 8 unit/integration tests for PyTorch DL models (skipped if torch not installed)."""

from __future__ import annotations

import numpy as np
import pytest

from emolab.contracts import DatasetIdentity, EEGDataset, Field, RepresentationType, SampleRef
from emolab.models import (
    TORCH_AVAILABLE,
    DLTrainingConfig,
    DeepConvNetModel,
    EEGNetModel,
    PyTorchTrainer,
    ShallowConvNetModel,
    load_dl_checkpoint,
)
from emolab.splits import AdaptiveSplitSelector, FoldContext, ProtocolID

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch (torch) not installed in .venv")


def test_dl_models_trainer_checkpoint_and_leakage_guard(tmp_path):
    rng = np.random.default_rng(7)
    X = rng.standard_normal((16, 4, 128)).astype(np.float32)
    y = np.array([i % 2 for i in range(16)], dtype=int)
    samples = tuple(
        SampleRef(sample_id=f"s_{i}", subject_id=Field.known(f"S{i // 4}"), session_id=Field.known("ses1"), trial_id=Field.known(f"t{i}"))
        for i in range(16)
    )
    ds = EEGDataset(
        identity=DatasetIdentity(dataset_id="p8_dl", dataset_version="v1"),
        representation_type=RepresentationType.EPOCHED_EEG,
        data=X,
        axes=("trials", "channels", "time"),
        sampling_frequency=Field.known(128.0),
        samples=samples,
        labels=y,
    )
    plan = AdaptiveSplitSelector().generate_splits(ds, protocol_id=ProtocolID.P01_LOSO)
    b = plan.manifest.folds[0]
    ctx = FoldContext(b)

    trainer = PyTorchTrainer()
    for cls in (EEGNetModel, ShallowConvNetModel, DeepConvNetModel):
        m = cls()
        res = trainer.train_fold(
            model=m,
            X=X,
            y=y,
            fold_ctx=ctx,
            cfg=DLTrainingConfig(epochs=2, batch_size=4, checkpoint_dir=tmp_path),
        )
        assert len(res.train_loss_history) >= 1
        assert res.checkpoint_path is not None
        probs = m.predict_proba(X[list(b.test_indices)])
        assert probs.shape == (len(b.test_indices), 2)
        load_dl_checkpoint(res.checkpoint_path, m)
