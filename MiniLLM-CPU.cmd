@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Run the README setup commands first.
    pause
    exit /b 1
)
if not "%~1"=="" (
    "%PY%" minillm.py %*
    exit /b
)
choice /c GTRQ /m "[G]enerate, [T]rain, [R]esume, [Q]uit"
if errorlevel 255 exit /b 1
if errorlevel 4 exit /b 0
if errorlevel 3 goto resume
if errorlevel 2 goto train
if exist "runs\local\model.pt" (
    "%PY%" minillm.py generate --weights runs/local/model.pt
    goto done
)
"%PY%" minillm.py generate
goto done
:resume
"%PY%" minillm.py train --run runs/local --output runs/local/model.pt --resume
goto done
:train
"%PY%" minillm.py train --run runs/local --output runs/local/model.pt
:done
set "RESULT=%errorlevel%"
pause
exit /b %RESULT%
