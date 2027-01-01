# BLK-01 / BLK-02 / BLK-03 Regression Proof (Pre-Fix `c5d5967` vs Current `HEAD`)

All three proofs below were executed locally against an extracted copy of commit **`c5d5967ff6d994082d8bbece2aee2259f71d007b`** (`git archive --format=zip c5d5967`) using the project virtual environment `D:\NEUROHACK\.venv\Scripts\python.exe`.

---

## BLK-01 — Multi-file dataset truncated to first payload

### Command
```powershell
Set-Location <scratch>\pre_c5d5967
D:\NEUROHACK\.venv\Scripts\python.exe -c "import tempfile, pathlib, numpy as np; from emolab.ingest import IngestionService, DatasetProfileConfig, SemanticMapping; d = pathlib.Path(tempfile.mkdtemp()); [np.savez(d / f'sub-0{i}_eeg.npz', X=np.ones((4, 2, 16)) * i, y=np.array([0,1,0,1])) for i in (1,2,3)]; p = DatasetProfileConfig.model_validate({'schema_version':'1.0.0','draft':False,'confirmed_by_user':True,'structure':{'representation':'epoched_eeg'},'sampling':{'sfreq_hz':128.0,'units':'uV'},'channels':{'names':('C3','C4')}}); r = IngestionService().ingest_with_profile(d, profile=p, mapping=SemanticMapping(array_key='X', label_key='y')); print('BLK-01 c5d5967 shape:', r.normalization.dataset.data.shape)"
```

### Pre-fix output on `c5d5967` (FAIL — 2 of 3 files silently dropped)
```text
Command exited with code 0.
BLK-01 c5d5967 shape: (4, 2, 16)
```

### Post-fix output on current `HEAD` (PASS — all 3 files concatenated)
```text
Command exited with code 0.
BLK-01 HEAD shape: (12, 2, 16)
```

---

## BLK-02 — Variable-length trials unnormalizable

### Command
```powershell
Set-Location <scratch>\pre_c5d5967
D:\NEUROHACK\.venv\Scripts\python.exe -c "import tempfile, pathlib, numpy as np, scipy.io as sio; from emolab.ingest import IngestionService, DatasetProfileConfig; d = pathlib.Path(tempfile.mkdtemp()); f = d / 'varlen.mat'; sio.savemat(f, {'eeg': {'trial1': np.ones((2, 16)), 'trial2': np.ones((2, 24))}}); p = DatasetProfileConfig.model_validate({'schema_version':'1.0.0','draft':False,'confirmed_by_user':True,'signals':{'nested_field_path':'eeg'},'axes':{'order':('channels','time')},'sampling':{'sfreq_hz':128.0,'units':'uV'},'channels':{'names':('C3','C4')}}); r = IngestionService().ingest_with_profile(f, profile=p); print('BLK-02 c5d5967 shape:', r.normalization.dataset.data.shape)"
```

### Pre-fix output on `c5d5967` (FAIL — exit 1)
```text
Command exited with code 1.

Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "...\pre_c5d5967\emolab\ingest\service.py", line 126, in ingest_with_profile
    return AdaptabilityPipeline().ingest(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "...\pre_c5d5967\emolab\ingest\adaptability_pipeline.py", line 112, in ingest
    resolved = self.resolver.resolve(
               ^^^^^^^^^^^^^^^^^^^^^^
  File "...\pre_c5d5967\emolab\ingest\harmonization.py", line 563, in resolve
    raise MappingValidationError("Payload data is None; Phase 4 resolution requires materialized signal/feature array")
emolab.ingest.exceptions.MappingValidationError: Payload data is None; Phase 4 resolution requires materialized signal/feature array
```

### Post-fix output on current `HEAD` (PASS — exit 0)
```text
Command exited with code 0.
BLK-02 HEAD shape: (2, 40)
```

---

## BLK-03 — Continuous ratings never extracted from file

### Command
```powershell
Set-Location <scratch>\pre_c5d5967
D:\NEUROHACK\.venv\Scripts\python.exe -c "import tempfile, pathlib, numpy as np, scipy.io as sio; from emolab.ingest import IngestionService, DatasetProfileConfig, SemanticMapping, TargetTransformSpec; d = pathlib.Path(tempfile.mkdtemp()); f = d / 'sub-01_r.npz'; np.savez(f, X=np.ones((4, 2, 16)), valence=np.array([2.5, 4.0, 6.5, 8.0])); p = DatasetProfileConfig.model_validate({'schema_version':'1.0.0','draft':False,'confirmed_by_user':True,'structure':{'representation':'epoched_eeg'},'sampling':{'sfreq_hz':128.0,'units':'uV'},'channels':{'names':('C3','C4')},'labels':{'label_type':'continuous_rating','rating_dimensions':('valence',)}}); r = IngestionService().ingest_with_profile(f, profile=p, mapping=SemanticMapping(array_key='X', require_labels=True), target_transform=TargetTransformSpec(source_dimension='valence', threshold=5.0)); print('BLK-03 OK:', r.normalization.dataset.labels)"
```

### Pre-fix output on `c5d5967` (FAIL — exit 1)
```text
Command exited with code 1.

Traceback (most recent call last):
  File "<string>", line 1, in <module>
  File "...\pre_c5d5967\emolab\ingest\service.py", line 126, in ingest_with_profile
    return AdaptabilityPipeline().ingest(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "...\pre_c5d5967\emolab\ingest\adaptability_pipeline.py", line 112, in ingest
    resolved = self.resolver.resolve(
               ^^^^^^^^^^^^^^^^^^^^^^
  File "...\pre_c5d5967\emolab\ingest\harmonization.py", line 645, in resolve
    labels_arr, lspec, ratings_out = resolve_labels_and_targets(
                                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "...\pre_c5d5967\emolab\ingest\harmonization.py", line 329, in resolve_labels_and_targets
    raise MappingValidationError(
emolab.ingest.exceptions.MappingValidationError: TargetTransformSpec source_dimension='valence' not in continuous_ratings
```

### Post-fix output on current `HEAD` (PASS)
Covered by `tests/integration/test_cli_commands_matrix.py::test_ratings_read_from_file_not_injected` (real `.npz` on disk, zero `raw_metadata=` injection):
```text
tests/integration/test_cli_commands_matrix.py::test_ratings_read_from_file_not_injected PASSED
```
