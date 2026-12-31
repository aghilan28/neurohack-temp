<#
.SYNOPSIS
Reproducible PowerShell environment setup for NeuroHack 2027 (emolab).
Supports both online PyPI installation and offline wheelhouse installation (-Offline).
#>
[CmdletBinding()]
param(
    [switch]$Offline
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Fail([string]$Message) {
    Write-Error "SETUP FAILED: $Message"
    exit 1
}

Write-Host "=== NeuroHack 2027 Environment Setup ==="
Write-Host "Workspace: $Root"

# 1. Check Python availability and version
$pyCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $pyCmd) { Fail "Python executable not found on PATH." }
$pyVer = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
if ($LASTEXITCODE -ne 0) { Fail "Failed to query Python version." }
$pyMajorMinor = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ([version]$pyMajorMinor -lt [version]"3.10") {
    Fail "Python >= 3.10 required, found $pyVer."
}
Write-Host "System Python: $pyVer ($($pyCmd.Source))"

# 2. Verify workspace
foreach ($req in @("foundation", "emolab", "requirements-core.txt", "requirements-dev.txt", "pyproject.toml")) {
    if (-not (Test-Path (Join-Path $Root $req))) {
        Fail "Missing required workspace path: $req"
    }
}

# 3. Create .venv if absent
$VenvDir = Join-Path $Root ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating virtual environment at $VenvDir ..."
    & python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPython)) {
        Fail "Failed to create .venv."
    }
} else {
    Write-Host "Using existing .venv at $VenvDir"
}

# 4. Verify pip in .venv (do not unpinned-upgrade pip)
$pipVer = & $VenvPip --version
if ($LASTEXITCODE -ne 0) { Fail "pip not functional inside .venv." }
Write-Host "Venv pip: $pipVer"

# 5 & 6. Install core and dev dependencies
$CoreReq = Join-Path $Root "requirements-core.txt"
$DevReq = Join-Path $Root "requirements-dev.txt"
$Wheelhouse = Join-Path $Root "wheelhouse"

if ($Offline) {
    if (-not (Test-Path $Wheelhouse)) {
        Fail "Offline mode requested, but wheelhouse directory does not exist: $Wheelhouse"
    }
    Write-Host "Installing core & dev dependencies OFFLINE from $Wheelhouse ..."
    & $VenvPip install --no-index --find-links $Wheelhouse -r $CoreReq -r $DevReq
} else {
    Write-Host "Installing core & dev dependencies from PyPI ..."
    & $VenvPip install -r $CoreReq -r $DevReq
}
if ($LASTEXITCODE -ne 0) { Fail "Dependency installation failed." }

# 7. Install foundation compatibility .pth shim inside .venv
$SitePackages = Join-Path $VenvDir "Lib\site-packages"
$PthFile = Join-Path $SitePackages "neurohack_foundation_compat.pth"
Set-Content -Path $PthFile -Value "$Root`nimport emolab._compat; emolab._compat.install_foundation_shims()" -Encoding ASCII

# 8. Verify installed package versions
Write-Host "Verifying core package versions ..."
& $VenvPython -c "
import importlib.metadata as md
required = ['numpy', 'scipy', 'pandas', 'scikit-learn', 'mne', 'h5py', 'PyYAML', 'pydantic', 'joblib', 'matplotlib', 'pytest', 'ruff']
for pkg in required:
    print(f'  {pkg}=={md.version(pkg)}')
"
if ($LASTEXITCODE -ne 0) { Fail "Package version verification failed." }

# 9. Run import checks
Write-Host "Running foundation & emolab import checks ..."
& $VenvPython -c "
import emolab
from foundation.signal_processing.filtering.filters import FilteringEngine
from foundation.signal_processing.preprocessing.pipeline import ProcessingPipeline
from foundation.eeg_ingestion.ingestion import load_eeg
from foundation.datasets.splits import patient_disjoint_split
from foundation.evaluation.metrics import compute_metrics
from foundation.provenance.provenance import hash_obj
print('All core foundation and emolab imports succeeded.')
"
if ($LASTEXITCODE -ne 0) { Fail "Import verification failed." }

# 10. Run environment smoke tests
Write-Host "Running pytest verification suite ..."
$PytestExe = Join-Path $VenvDir "Scripts\pytest.exe"
& $PytestExe -q
if ($LASTEXITCODE -ne 0) { Fail "Pytest smoke tests failed." }

# 11. Produce setup report
$RunsDir = Join-Path $Root "runs"
if (-not (Test-Path $RunsDir)) { New-Item -ItemType Directory -Force -Path $RunsDir | Out-Null }
$ReportPath = Join-Path $RunsDir "setup_report.txt"
$Report = @(
    "NeuroHack 2027 Setup Report",
    "Timestamp: $(Get-Date -Format 'o')",
    "Mode: $(if ($Offline) { 'OFFLINE (wheelhouse)' } else { 'ONLINE (PyPI)' })",
    "Python: $pyVer",
    "Venv: $VenvDir",
    "Status: PASS"
)
Set-Content -Path $ReportPath -Value $Report -Encoding UTF8
Write-Host "=== Setup completed successfully. Report: $ReportPath ==="
exit 0
