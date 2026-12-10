@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || (
    echo Could not open the PVZSim folder. 1>&2
    pause
    exit /b 1
)

set "venv_python=.venv\Scripts\python.exe"
set "check_python=import sys, tkinter; sys.exit(sys.version_info < (3, 11))"
set "python_cmd="
if exist "%venv_python%" (
    "%venv_python%" -c "%check_python%" >nul 2>&1
    if errorlevel 1 (
        echo The existing .venv does not provide Python 3.11 or newer with Tkinter. 1>&2
        echo Rename .venv and run this file again. 1>&2
        goto :failed
    )
    set "python_cmd=%venv_python%"
) else (
    python.exe -c "%check_python%" >nul 2>&1
    if not errorlevel 1 set "python_cmd=python.exe"
    if not defined python_cmd (
        py.exe -3 -c "%check_python%" >nul 2>&1
        if not errorlevel 1 set "python_cmd=py.exe -3"
    )
    if not defined python_cmd (
        echo Install Python 3.11 or newer with Tkinter from python.org, then run this file again. 1>&2
        goto :failed
    )
)

%python_cmd% -c "import sys; from importlib.util import find_spec; sys.exit(any(find_spec(name) is None for name in ('simpy', 'numpy', 'scipy', 'matplotlib')))" >nul 2>&1
if errorlevel 1 (
    if not exist "%venv_python%" (
        echo Creating .venv...
        %python_cmd% -m venv .venv || goto :failed
    )
    echo Installing PVZSim dependencies in .venv...
    "%venv_python%" -m pip install -e . || goto :failed
    set "python_cmd=%venv_python%"
)

%python_cmd% -m pvzsim || goto :failed
popd
exit /b 0

:failed
popd
echo Could not start PVZSim. See the message above. 1>&2
pause
exit /b 1
