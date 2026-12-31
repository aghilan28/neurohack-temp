<#
.SYNOPSIS
Independently verifies an existing .venv without reinstalling or repairing packages.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

function Fail([string]$Message) {
    Write-Error "VERIFY FAILED: $Message"
    exit 1
}

$VenvDir = Join-Path $Root ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
$PytestExe = Join-Path $VenvDir "Scripts\pytest.exe"

if (-not (Test-Path $VenvPython)) { Fail ".venv python not found at $VenvPython" }
if (-not (Test-Path $VenvPip)) { Fail ".venv pip not found at $VenvPip" }
if (-not (Test-Path $PytestExe)) { Fail ".venv pytest not found at $PytestExe" }

$PthFile = Join-Path $VenvDir "Lib\site-packages\neurohack_foundation_compat.pth"
if (-not (Test-Path $PthFile)) { Fail "Foundation compat .pth missing at $PthFile" }

Write-Host "Verifying Python resolution inside .venv ..."
$ResolvedExe = & $VenvPython -c "import sys; print(sys.executable)"
if ($ResolvedExe -notlike "*\.venv\Scripts\python.exe") {
    Fail "Python did not resolve to .venv: $ResolvedExe"
}

Write-Host "Checking pip check (dependency consistency) ..."
& $VenvPip check
if ($LASTEXITCODE -ne 0) { Fail "pip check reported dependency conflicts." }

Write-Host "Verifying foundation and emolab imports ..."
& $VenvPython -c "
import emolab
from foundation.signal_processing.filtering.filters import FilteringEngine
from foundation.signal_processing.preprocessing.pipeline import ProcessingPipeline
from foundation.eeg_ingestion.ingestion import load_eeg
from foundation.datasets.splits import patient_disjoint_split
from foundation.datasets.v1_splits import patient_disjoint_split as v1_split
from foundation.evaluation.metrics import compute_metrics
from foundation.provenance.provenance import hash_obj
print('Imports OK')
"
if ($LASTEXITCODE -ne 0) { Fail "Foundation/emolab imports failed." }

Write-Host "Running pytest suite ..."
& $PytestExe -q
if ($LASTEXITCODE -ne 0) { Fail "Pytest verification failed." }

Write-Host "=== Environment Verification: PASS ==="
exit 0
