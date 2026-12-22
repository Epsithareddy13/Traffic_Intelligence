@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe py -3.13 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python research_app.py
pause
