# Start the local demo on Windows without Docker: creates .venv on first run, then serves the UI.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Test-Path ".venv")) { py -3 -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --quiet --upgrade pip
& .\.venv\Scripts\python.exe -m pip install --quiet -e ".[web]"

$port = if ($env:PORT) { $env:PORT } else { "8000" }
Write-Host "Open http://127.0.0.1:$port in your browser. Press Ctrl+C to stop."
& .\.venv\Scripts\biomed-rag.exe serve --port $port
