import sys, json, numpy as np

# Strictly isolate sys.path to D:\NEUROHACK only (no D:\Neurovision\neurovision_ai)
sys.path = [p for p in sys.path if "neurovision_ai" not in p.lower()]
sys.path.insert(0, r"D:\NEUROHACK")

res = {"imports": {}, "file_paths": {}, "functional_checks": {}}

targets = [
    "foundation.provenance.provenance",
    "foundation.evaluation.metrics",
    "foundation.signal_processing.filtering.filters",
    "foundation.signal_processing.preprocessing.pipeline",
    "foundation.eeg_ingestion.ingestion",
    "foundation.datasets.splits",
    "foundation.datasets.v1_splits",
]

for mod in targets:
    try:
        m = __import__(mod, fromlist=["*"])
        fp = getattr(m, "__file__", None)
        res["imports"][mod] = {"ok": True, "inside_neurohack": (fp is not None and fp.lower().startswith(r"d:\neurohack"))}
        res["file_paths"][mod] = fp
    except Exception as e:
        res["imports"][mod] = {"ok": False, "err_type": type(e).__name__, "err": str(e)}

# Functional checks
from foundation.provenance.provenance import hash_obj
h1 = hash_obj({"a": 1, "b": [2, 3]})
h2 = hash_obj({"b": [2, 3], "a": 1})
res["functional_checks"]["provenance_hash_deterministic"] = (h1 == h2 and len(h1) == 64)

from foundation.evaluation.metrics import compute_metrics
overall, _ = compute_metrics(np.array([[0.9, 0.1], [0.2, 0.8]]), np.array([0, 1]), ("neg", "pos"))
res["functional_checks"]["evaluation_metrics_acc"] = overall["accuracy"]

from foundation.signal_processing.filtering.filters import FilteringEngine
eng = FilteringEngine()
bp, _ = eng.bandpass(np.ones((2, 256), dtype=np.float64), 256.0, 1.0, 40.0)
res["functional_checks"]["filtering_shape"] = list(bp.shape)

from foundation.signal_processing.preprocessing.pipeline import ProcessingPipeline
pipe = ProcessingPipeline()
clean, steps, _, _, _ = pipe.run(np.ones((2, 256), dtype=np.float64), 256.0, ("Fp1", "Fp2"), ())
res["functional_checks"]["preprocessing_steps"] = [s.operation for s in steps]

from foundation.eeg_ingestion.ingestion import load_eeg
parsed = load_eeg(r"D:\NEUROHACK\tests\fixtures\eeg\valid.edf")
res["functional_checks"]["eeg_ingestion_valid_edf"] = {"parse_ok": parsed.parse_ok, "sfreq": parsed.sampling_frequency}

from foundation.datasets.splits import patient_disjoint_split
sp = patient_disjoint_split(("s1","s2","s3","s4"), ("p1","p1","p2","p3"))
res["functional_checks"]["datasets_splits_disjoint"] = sp.patient_disjoint

from foundation.datasets.v1_splits import patient_disjoint_split as v1_split
from foundation.datasets.catalog import EEGDataset
ds = EEGDataset(
    windows=np.zeros((6, 2, 16), dtype=np.float32),
    labels=np.array([0, 1, 0, 1, 0, 1]),
    patient_ids=np.array(["p1", "p1", "p2", "p2", "p3", "p3"]),
    sites=np.array(["s1"]*6), montages=np.array(["10-20"]*6), channel_names=("Fp1", "Fp2"),
    sampling_rate_hz=256.0,
    class_names=("neg", "pos"),
    dataset_version="test_v1",
)
v1_sp = v1_split(ds)
v1_sp.assert_patient_disjoint()
res["functional_checks"]["v1_splits_disjoint_ok"] = True

print(json.dumps(res, indent=2))


