"""Phase 4 Environment Diagnostics Entry Point.

Produces PHASE4_ENVIRONMENT_DIAGNOSTICS.json with PASS / WARNING / FAIL / NOT TESTED
statuses for every required infrastructure check.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CORE_REQUIRED = {
    "numpy": "1.26.4",
    "scipy": "1.17.1",
    "pandas": "2.2.2",
    "scikit-learn": "1.6.1",
    "mne": "1.12.1",
    "h5py": "3.12.1",
    "PyYAML": "6.0.2",
    "pydantic": "2.7.4",
    "joblib": "1.4.2",
    "matplotlib": "3.11.2",
    "pytest": "9.0.3",
    "ruff": "0.9.6",
}

OPTIONAL_PACKAGES = [
    "PyWavelets",
    "antropy",
    "pyriemann",
    "xgboost",
    "lightgbm",
    "torch",
]

FOUNDATION_MODULES = [
    "foundation.signal_processing.filtering.filters",
    "foundation.signal_processing.preprocessing.pipeline",
    "foundation.eeg_ingestion.ingestion",
    "foundation.datasets.splits",
    "foundation.datasets.v1_splits",
    "foundation.evaluation.metrics",
    "foundation.provenance.provenance",
]


def _check_writable(path: Path) -> str:
    if not path.exists():
        return "FAIL"
    probe = path / ".write_probe.tmp"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return "PASS"
    except OSError:
        return "FAIL"


def main() -> int:
    in_venv = sys.prefix != sys.base_prefix
    venv_status = "PASS" if in_venv and ".venv" in sys.executable.lower() else "WARNING"

    installed_core: dict[str, str] = {}
    missing_core: list[str] = []
    version_mismatches: list[str] = []
    for pkg, expected in CORE_REQUIRED.items():
        try:
            ver = md.version(pkg)
            installed_core[pkg] = ver
            if ver != expected:
                version_mismatches.append(f"{pkg}: expected {expected}, got {ver}")
        except md.PackageNotFoundError:
            missing_core.append(pkg)

    optional_available: dict[str, str | None] = {}
    for pkg in OPTIONAL_PACKAGES:
        try:
            optional_available[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            optional_available[pkg] = None

    foundation_status: dict[str, str] = {}
    for mod in FOUNDATION_MODULES:
        try:
            m = importlib.import_module(mod)
            fp = getattr(m, "__file__", "") or ""
            inside = str(ROOT).lower() in fp.lower()
            foundation_status[mod] = "PASS" if inside else "FAIL"
        except Exception as exc:
            foundation_status[mod] = f"FAIL ({type(exc).__name__}: {exc})"

    writable_dirs = {
        "runs": _check_writable(ROOT / "runs"),
        "docs": _check_writable(ROOT / "docs"),
        "tests": _check_writable(ROOT / "tests"),
    }

    disk = shutil.disk_usage(str(ROOT))
    free_gb = round(disk.free / (1024**3), 2)

    wheelhouse_dir = ROOT / "wheelhouse"
    wheels = list(wheelhouse_dir.glob("*.whl")) if wheelhouse_dir.exists() else []
    wheelhouse_status = "PASS" if len(wheels) >= len(CORE_REQUIRED) else "WARNING"

    pytest_exe = ROOT / ".venv" / "Scripts" / "pytest.exe"
    test_runner_status = "PASS" if pytest_exe.exists() else "FAIL"

    try:
        git_proc = subprocess.run(
            ["git", "status", "--short"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        git_status = "PASS" if git_proc.returncode == 0 else "WARNING (not a git repository)"
    except Exception as exc:
        git_status = f"WARNING ({type(exc).__name__})"

    critical_failures = (
        bool(missing_core)
        or bool(version_mismatches)
        or any(v != "PASS" for v in foundation_status.values())
        or any(v != "PASS" for v in writable_dirs.values())
        or test_runner_status != "PASS"
    )

    if critical_failures:
        verdict = "FAIL"
    elif venv_status != "PASS" or wheelhouse_status != "PASS" or str(git_status).startswith("WARNING"):
        verdict = "PASS_WITH_WARNINGS"
    else:
        verdict = "PASS"

    report = {
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "virtual_environment": {
            "status": venv_status,
            "in_venv": in_venv,
            "sys_prefix": sys.prefix,
        },
        "dependencies": {
            "status": "FAIL" if (missing_core or version_mismatches) else "PASS",
            "installed_core": installed_core,
            "missing_required": missing_core,
            "version_mismatches": version_mismatches,
            "optional_available": optional_available,
        },
        "foundation_imports": {
            "status": "FAIL" if any(v != "PASS" for v in foundation_status.values()) else "PASS",
            "modules": foundation_status,
        },
        "writable_directories": writable_dirs,
        "disk_space_gb": {"free": free_gb, "status": "PASS" if free_gb > 5.0 else "WARNING"},
        "wheelhouse": {"status": wheelhouse_status, "wheel_count": len(wheels)},
        "test_runner": {"status": test_runner_status, "path": str(pytest_exe)},
        "git_status": git_status,
        "overall_verdict": verdict,
    }

    out_path = ROOT / "PHASE4_ENVIRONMENT_DIAGNOSTICS.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Diagnostics written to {out_path} (verdict={verdict})")
    return 1 if verdict == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
