@echo off
rem Makes the Python env .venv\ next to this file and installs everything (no Anaconda needed).
rem Python: %DQN_PYTHON% if set, else "py -3.11", else a python 3.9+ on PATH. If none is found,
rem Python 3.11 is installed for this user with winget (Windows' own package manager).
rem The RUN_*.bat files use .venv\ through activate_env.bat. Re-running reuses .venv\.
setlocal
cd /d "%~dp0"
if not exist test_logs mkdir test_logs
set "LOG=test_logs\setup_env.txt"
echo ==== setup start %date% %time% ==== > "%LOG%"
set "VPY=.venv\Scripts\python.exe"
if exist "%VPY%" goto venvexists

echo [1/4] Finding Python ...
set "BASEPY="
if defined DQN_PYTHON set "BASEPY=%DQN_PYTHON%"
if not defined BASEPY call :trypy py -3.11
if not defined BASEPY call :trypy "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined BASEPY call :trypy python
if defined BASEPY goto makevenv
echo       none found - installing Python 3.11 with winget ...
winget install -e --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
call :trypy "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if not defined BASEPY goto nopython

:makevenv
echo       using %BASEPY%
echo [2/4] Creating .venv ...
%BASEPY% -m venv .venv >> "%LOG%" 2>&1
if errorlevel 1 goto fail
goto install
:venvexists
echo [1/4] .venv already exists - reusing it.
echo [2/4] -

:install
"%VPY%" -c "import sys; print('env:', sys.executable, sys.version)" >> "%LOG%" 2>&1
if errorlevel 1 goto fail
echo [3/4] Installing PyTorch CUDA 12.8 build - about 3 GB, may take a few minutes ...
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1
"%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [4/4] Installing the rest of requirements.txt ...
"%VPY%" -m pip install -r requirements.txt >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [+] Checking packages and running selftest ...
set KMP_DUPLICATE_LIB_OK=TRUE
echo ==== check_env ==== >> "%LOG%"
"%VPY%" test_logs\check_env.py >> "%LOG%" 2>&1
echo ==== selftest ==== >> "%LOG%"
"%VPY%" selftest.py >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo ==== END OK ==== >> "%LOG%"
echo.
echo Done. .venv is ready. Log: %LOG%
pause
exit /b 0

rem sets BASEPY to the given command if it runs a 64-bit Python 3.9+ (skips the Microsoft Store stub)
:trypy
%* -c "import sys, struct; assert sys.version_info >= (3, 9) and struct.calcsize('P') == 8" >nul 2>&1
if not errorlevel 1 set "BASEPY=%*"
exit /b 0

:nopython
echo Could not find or install Python 3.11. Install it from python.org (64-bit), then run this again.
pause
exit /b 1

:fail
echo ==== FAILED ==== >> "%LOG%"
echo.
echo Something failed. See %LOG%
pause
exit /b 1
