[CmdletBinding()]
param([switch]$NoLaunch)

$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONUTF8 = '1'
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
            throw 'Install Python 3.12 x64 with the Windows Python launcher, then rerun setup.ps1.'
        }
        & py -3.12 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Could not create .venv. Check that py -3.12 is available.' }
    }

    & $python -m pip install --disable-pip-version-check -q -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw 'Could not install requirements.txt.' }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'pip check failed.' }

    & $python -m scripts.setup_project
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    if (-not $NoLaunch) {
        & $python -m streamlit run app.py --server.headless true --server.address 127.0.0.1
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
} finally {
    Pop-Location
}
