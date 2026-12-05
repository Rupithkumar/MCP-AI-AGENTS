<#
.SYNOPSIS
  One-click setup and launcher for AegisMCP on Windows PowerShell.
.EXAMPLE
  .\run.ps1            # Auto-setup venv, verify tests, open Security Console UI (port 8090)
  .\run.ps1 demo       # Run 6-step zero-trust CLI walkthrough
  .\run.ps1 benchmark  # Run 14-case Baseline vs. Guarded adversarial benchmark
  .\run.ps1 test       # Run all unit, stdio/HTTP proxy, HITL & UI tests
  .\run.ps1 gateway    # Start live MCP 2026-07-28 HTTP Proxy Gateway (port 8091)
#>
param(
    [ValidateSet("ui", "demo", "benchmark", "test", "gateway")]
    [string]$Mode = "ui"
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[AegisMCP] Creating isolated Python virtual environment (.venv)..." -ForegroundColor Cyan
    python -m venv .venv
    Write-Host "[AegisMCP] Installing package dependencies (pydantic)..." -ForegroundColor Cyan
    & $VenvPython -m pip install --upgrade pip --quiet
    & $VenvPython -m pip install -e . --quiet
}

switch ($Mode) {
    "test" {
        & $VenvPython -W default -m unittest discover -s tests -v
    }
    "demo" {
        & $VenvPython -m src.cli demo
    }
    "benchmark" {
        & $VenvPython -m src.cli benchmark
    }
    "gateway" {
        Write-Host "[AegisMCP] Starting MCP 2026-07-28 HTTP Proxy Gateway on http://127.0.0.1:8091 ..." -ForegroundColor Green
        & $VenvPython -m src.cli gateway --port 8091
    }
    "ui" {
        Write-Host "[AegisMCP] Verifying test suite before launch..." -ForegroundColor Cyan
        & $VenvPython -m unittest discover -s tests
        Write-Host "[AegisMCP] Launching Security Console at http://127.0.0.1:8090 ..." -ForegroundColor Green
        Start-Process "http://127.0.0.1:8090"
        & $VenvPython -m src.cli ui --port 8090
    }
}
