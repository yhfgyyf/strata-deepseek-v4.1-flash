@echo off
setlocal
set "STRATA_ROOT=%~dp0"
if "%STRATA_ROOT:~-1%"=="\" set "STRATA_ROOT=%STRATA_ROOT:~0,-1%"
set "STRATA_PREBUILT=1"
if not defined STRATA_DEFAULT_VARIANT set "STRATA_DEFAULT_VARIANT=GSQ-RCO-IQ2_XS-1214-Uncensored"
if not defined STRATA_DEFAULT_SOURCE set "STRATA_DEFAULT_SOURCE=huggingface"
if not defined STRATA_USER_DATA_DIR set "STRATA_USER_DATA_DIR=%LOCALAPPDATA%\Strata-DeepSeek41"
set "PYTHONUTF8=1"
set "PATH=%STRATA_ROOT%\bin;%PATH%"

set "PY=%STRATA_ROOT%\python\python.exe"
if not exist "%PY%" set "PY=%STRATA_ROOT%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

if "%~1"=="" (
  "%PY%" "%STRATA_ROOT%\tools\deepseek41\launcher.py" gui
) else (
  "%PY%" "%STRATA_ROOT%\tools\deepseek41\launcher.py" %*
)
endlocal
