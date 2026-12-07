# Launch script for the Smart Food Waste Monitor Streamlit Dashboard
$ErrorActionPreference = "Stop"

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at $VenvPython. Create it with 'python -m venv .venv' and install requirements.txt."
}

& $VenvPython -m streamlit run (Join-Path $PSScriptRoot "dashboard\app.py")
