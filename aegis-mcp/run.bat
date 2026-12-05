@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [AegisMCP] Creating virtual environment and installing dependencies...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python 3.10+ not found on PATH.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
    ".venv\Scripts\python.exe" -m pip install -e . --quiet
)

echo [AegisMCP] Running verification tests...
".venv\Scripts\python.exe" -m unittest discover -s tests
if errorlevel 1 (
    echo Tests failed. Check output above.
    pause
    exit /b 1
)

echo [AegisMCP] Opening Zero-Trust Security Console at http://127.0.0.1:8090 ...
start "" "http://127.0.0.1:8090"
".venv\Scripts\python.exe" -m src.cli ui --port 8090
pause
