@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.11 -m venv .venv 2>nul
        if errorlevel 1 py -3 -m venv .venv 2>nul
    )
    if not exist .venv\Scripts\python.exe python -m venv .venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Install 64-bit Python 3.11+ and retry.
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
