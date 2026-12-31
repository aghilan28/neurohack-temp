# Transfer Manifest

Total files transferred: **38** | All SHA-256 hashes verified: **True**

| Component | Source Path | Destination Path | Size (B) | Source SHA-256 | Dest SHA-256 | Match |
|---|---|---|---:|---|---|---|
| Signal Filtering | `backend\signal_processing\filtering\filters.py` | `foundation\signal_processing\filtering\filters.py` | 4636 | `9407B74325CCDF66...` | `9407B74325CCDF66...` | True |
| Signal Filtering | `backend\signal_processing\filtering\__init__.py` | `foundation\signal_processing\filtering\__init__.py` | 454 | `9FA4DD20EEE34570...` | `9FA4DD20EEE34570...` | True |
| Signal Filtering | `backend\signal_processing\version.py` | `foundation\signal_processing\version.py` | 2090 | `F482CFBA2F4EB908...` | `F482CFBA2F4EB908...` | True |
| Signal Filtering | `backend\signal_processing\models\domain.py` | `foundation\signal_processing\models\domain.py` | 24532 | `C954EB4EB78E7AF5...` | `C954EB4EB78E7AF5...` | True |
| Signal Filtering | `backend\signal_processing\models\__init__.py` | `foundation\signal_processing\models\__init__.py` | 1482 | `1F0105C0ED631F0F...` | `1F0105C0ED631F0F...` | True |
| Preprocessing Pipeline | `backend\signal_processing\preprocessing\pipeline.py` | `foundation\signal_processing\preprocessing\pipeline.py` | 6072 | `6558ED0C139322F1...` | `6558ED0C139322F1...` | True |
| Preprocessing Pipeline | `backend\signal_processing\preprocessing\loader.py` | `foundation\signal_processing\preprocessing\loader.py` | 3190 | `21A7487853A83910...` | `21A7487853A83910...` | True |
| Preprocessing Pipeline | `backend\signal_processing\preprocessing\__init__.py` | `foundation\signal_processing\preprocessing\__init__.py` | 705 | `0CF8D8F680DA2308...` | `0CF8D8F680DA2308...` | True |
| Preprocessing Pipeline | `backend\signal_processing\artifacts\removal.py` | `foundation\signal_processing\artifacts\removal.py` | 8675 | `455F223B0EA379E4...` | `455F223B0EA379E4...` | True |
| Preprocessing Pipeline | `backend\signal_processing\artifacts\detection.py` | `foundation\signal_processing\artifacts\detection.py` | 10184 | `84B75E58E4315BC6...` | `84B75E58E4315BC6...` | True |
| Preprocessing Pipeline | `backend\signal_processing\artifacts\__init__.py` | `foundation\signal_processing\artifacts\__init__.py` | 674 | `D23E5576E5040908...` | `D23E5576E5040908...` | True |
| EEG Ingestion | `backend\eeg_foundation\ingestion\__init__.py` | `foundation\eeg_ingestion\ingestion\__init__.py` | 760 | `27E91F97FB87E60D...` | `27E91F97FB87E60D...` | True |
| EEG Ingestion | `backend\eeg_foundation\ingestion\formats.py` | `foundation\eeg_ingestion\ingestion\formats.py` | 3368 | `5951D5605ECEAEC2...` | `5951D5605ECEAEC2...` | True |
| EEG Ingestion | `backend\eeg_foundation\ingestion\reader.py` | `foundation\eeg_ingestion\ingestion\reader.py` | 8825 | `10FBC79C446CE93A...` | `10FBC79C446CE93A...` | True |
| EEG Ingestion | `backend\eeg_foundation\models\domain.py` | `foundation\eeg_ingestion\models\domain.py` | 22287 | `1377FDFE31B96538...` | `1377FDFE31B96538...` | True |
| EEG Ingestion | `backend\eeg_foundation\models\__init__.py` | `foundation\eeg_ingestion\models\__init__.py` | 1202 | `0FFC5467AEBFF2A1...` | `0FFC5467AEBFF2A1...` | True |
| EEG Ingestion | `backend\eeg_foundation\version.py` | `foundation\eeg_ingestion\version.py` | 1620 | `EA2502F4C23339FC...` | `EA2502F4C23339FC...` | True |
| Dataset Splitting | `backend\model_foundation\datasets\splits.py` | `foundation\datasets\splits.py` | 2479 | `CAEA504D1E3AB558...` | `CAEA504D1E3AB558...` | True |
| Dataset Splitting | `backend\model_foundation\models\domain.py` | `foundation\datasets\models\domain.py` | 21709 | `47BD9366ED5809BF...` | `47BD9366ED5809BF...` | True |
| Dataset Splitting | `backend\model_foundation\models\__init__.py` | `foundation\datasets\models\__init__.py` | 1087 | `E0593601288F5D50...` | `E0593601288F5D50...` | True |
| Dataset Splitting | `datasets\splits.py` | `foundation\datasets\v1_splits.py` | 6322 | `3C3C94FE3206B632...` | `3C3C94FE3206B632...` | True |
| Evaluation Metrics | `evaluation\metrics.py` | `foundation\evaluation\metrics.py` | 3912 | `1829BB410211880E...` | `1829BB410211880E...` | True |
| ML Provenance | `ml\provenance.py` | `foundation\provenance\provenance.py` | 1987 | `9A00BC44BFCF2D03...` | `9A00BC44BFCF2D03...` | True |
| Configuration | `pyproject.toml` | `configuration\pyproject.toml` | 2810 | `FE90F57D4B90ECDE...` | `FE90F57D4B90ECDE...` | True |
| Tests (Signal Processing) | `tests\test_signal_processing.py` | `tests\preprocessing\test_signal_processing.py` | 21598 | `9A8D3585219E132E...` | `9A8D3585219E132E...` | True |
| Tests (EEG Ingestion) | `tests\test_eeg_foundation.py` | `tests\eeg_ingestion\test_eeg_foundation.py` | 17930 | `7CFAF905B4401361...` | `7CFAF905B4401361...` | True |
| Tests (EEG Fixtures Helper) | `tests\_eeg_fixtures.py` | `tests\eeg_ingestion\_eeg_fixtures.py` | 6144 | `D686D1C85175AB8D...` | `D686D1C85175AB8D...` | True |
| Tests (EEG EDF Writer) | `tests\_eeg_edf_writer.py` | `tests\eeg_ingestion\_eeg_edf_writer.py` | 5428 | `1814B0281C8E18BB...` | `1814B0281C8E18BB...` | True |
| Tests (Evaluation) | `tests\test_evaluation_benchmark.py` | `tests\evaluation\test_evaluation_benchmark.py` | 4232 | `DD6F67457BBC61FE...` | `DD6F67457BBC61FE...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\corrupted.bdf` | `tests\fixtures\eeg\corrupted.bdf` | 5632 | `8E5933B12A5C5074...` | `8E5933B12A5C5074...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\corrupted.edf` | `tests\fixtures\eeg\corrupted.edf` | 4096 | `4974FDA0A6D72655...` | `4974FDA0A6D72655...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\unsupported.eeg` | `tests\fixtures\eeg\unsupported.eeg` | 276 | `1F8595F5CFFEAC32...` | `1F8595F5CFFEAC32...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\valid.bdf` | `tests\fixtures\eeg\valid.bdf` | 5632 | `10DEE10347D88E17...` | `10DEE10347D88E17...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\valid.edf` | `tests\fixtures\eeg\valid.edf` | 4096 | `D3E5AB4361CFE73D...` | `D3E5AB4361CFE73D...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\valid.set` | `tests\fixtures\eeg\valid.set` | 12128 | `667CD403A8076EAA...` | `667CD403A8076EAA...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\valid_bdf_plus.bdf` | `tests\fixtures\eeg\valid_bdf_plus.bdf` | 6080 | `B8B951568BC759F4...` | `B8B951568BC759F4...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\valid_edf_plus.edf` | `tests\fixtures\eeg\valid_edf_plus.edf` | 4480 | `E1E43937D7875E1E...` | `E1E43937D7875E1E...` | True |
| EEG Test Fixtures | `tests\fixtures\eeg\valid_raw.fif` | `tests\fixtures\eeg\valid_raw.fif` | 7066 | `B71218CD6DA67D25...` | `B71218CD6DA67D25...` | True |
