# One script that prepares everything on Windows (PowerShell).
#   .\setup.ps1            full run (downloads public Kaggle datasets, trains, evaluates)
#   .\setup.ps1 --sample   fast demo on the tiny synthetic sample (no downloads)
# If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# uv may be installed but not on PATH yet (fresh install, new terminal)
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[setup] uv not found, installing it (Python environment manager) ..."
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
}
uv --version

Write-Host "[setup] installing Python dependencies (uv sync) ..."
uv sync
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[setup] database + datasets + training ..."
uv run phishguard setup @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "[setup] demo scan of the sample .eml files ..."
uv run phishguard scan samples/eml
