@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    call :create_venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Install 64-bit Python 3.10-3.12 and retry.
        pause
        exit /b 1
    )
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install dependencies.
    pause
    exit /b 1
)
python research_app.py
pause
exit /b 0

:create_venv
for %%V in (3.12 3.11 3.10 3) do (
    py -%%V -c "import sys; raise SystemExit(0 if sys.maxsize > 2**32 else 1)" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -m venv .venv
        if not errorlevel 1 exit /b 0
    )
)
python -c "import sys; raise SystemExit(0 if sys.maxsize > 2**32 else 1)" >nul 2>&1
if not errorlevel 1 (
    python -m venv .venv
    if not errorlevel 1 exit /b 0
)
exit /b 1
