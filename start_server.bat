@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Create the project virtual environment using README.md.
    exit /b 1
)
"%PY%" -c "import fastapi, uvicorn" >nul 2>&1
if errorlevel 1 (
    echo Install the API dependencies with .venv\Scripts\python.exe -m pip install -r requirements-server.txt
    exit /b 1
)
"%PY%" server.py %*
exit /b %errorlevel%
