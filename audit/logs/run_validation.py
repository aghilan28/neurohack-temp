import sys, json, numpy as np

# Strictly isolate sys.path to D:\NEUROHACK only (no D:\Neurovision\neurovision_ai)
sys.path = [p for p in sys.path if "neurovision_ai" not in p.lower()]
sys.path.insert(0, r"D:\NEUROHACK")

res = {"imports": {}, "synthetic_checks": {}}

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
        __import__(mod)
        res["imports"][mod] = {"ok": True}
    except Exception as e:
        res["imports"][mod] = {"ok": False, "err_type": type(e).__name__, "err": str(e)}

# Synthetic checks for components that imported cleanly
if res["imports"]["foundation.provenance.provenance"]["ok"]:
    from foundation.provenance.provenance import hash_obj
    h1 = hash_obj({"a": 1, "b": [2, 3]})
    h2 = hash_obj({"b": [2, 3], "a": 1})
    res["synthetic_checks"]["provenance_hash_deterministic"] = (h1 == h2 and len(h1) == 64)

if res["imports"]["foundation.evaluation.metrics"]["ok"]:
    from foundation.evaluation.metrics import compute_metrics
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    y = np.array([0, 1])
    overall, _ = compute_metrics(probs, y, ("neg", "pos"))
    res["synthetic_checks"]["evaluation_metrics_acc"] = overall["accuracy"]

if res["imports"]["foundation.signal_processing.filtering.filters"]["ok"]:
    from foundation.signal_processing.filtering.filters import FilteringEngine
    eng = FilteringEngine()
    sig = np.ones((2, 256), dtype=np.float64)
    bp, cfg = eng.bandpass(sig, 256.0, 1.0, 40.0)
    res["synthetic_checks"]["filtering_shape"] = list(bp.shape)

print(json.dumps(res, indent=2))
