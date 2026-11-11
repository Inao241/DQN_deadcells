@echo off
rem Makes the Python env .venv\ next to this file and installs everything (no Anaconda needed).
rem Python: %DQN_PYTHON% if set, else "py -3.11", else a python 3.9+ on PATH. If none is found,
rem Python 3.11.9 is installed for this user (installer from the mirror, else winget).
rem Downloads go through the Aliyun mirror (mirrors.aliyun.com) by default, falling back to the
rem official sources if a step fails there; set DQN_MIRROR=official to skip the mirror.
rem The RUN_*.bat files use .venv\ through activate_env.bat. Re-running reuses .venv\.
setlocal
cd /d "%~dp0"
if not exist test_logs mkdir test_logs
set "LOG=test_logs\setup_env.txt"
echo ==== setup start %date% %time% ==== > "%LOG%"
set "MIRROR=aliyun"
if /i "%DQN_MIRROR%"=="official" set "MIRROR=official"
set "ALI=https://mirrors.aliyun.com"
set "ALI_PIP=-i %ALI%/pypi/simple/"
echo downloads: %MIRROR% >> "%LOG%"
echo       downloads: %MIRROR% (set DQN_MIRROR=official to skip the Aliyun mirror)
set "VPY=.venv\Scripts\python.exe"
if exist "%VPY%" goto venvexists

echo [1/4] Finding Python ...
set "BASEPY="
set "PY311=%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
if defined DQN_PYTHON set "BASEPY=%DQN_PYTHON%"
if not defined BASEPY call :trypy py -3.11
if not defined BASEPY call :trypy "%PY311%"
if not defined BASEPY call :trypy python
if defined BASEPY goto makevenv
if "%MIRROR%"=="official" goto pywinget
echo       none found - installing Python 3.11.9 from the Aliyun mirror ...
set "PYEXE=%TEMP%\dqn-python-3.11.9-amd64.exe"
curl.exe -L --fail --retry 3 --progress-bar -o "%PYEXE%" %ALI%/python-release/windows/python-3.11.9-amd64.exe
if errorlevel 1 goto pywinget
rem only run it if it carries a valid Python Software Foundation signature
powershell -NoProfile -Command "$s = Get-AuthenticodeSignature '%PYEXE%'; $s.Status, $s.SignerCertificate.Subject; if ($s.Status -eq 'Valid' -and $s.SignerCertificate.Subject -like '*Python Software Foundation*') { exit 0 } else { exit 1 }" >> "%LOG%" 2>&1
if errorlevel 1 goto pywinget
"%PYEXE%" /passive InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0 >> "%LOG%" 2>&1
call :trypy "%PY311%"
if defined BASEPY goto makevenv
:pywinget
echo       installing Python 3.11 with winget ...
winget install -e --id Python.Python.3.11 --scope user --silent --accept-package-agreements --accept-source-agreements >> "%LOG%" 2>&1
call :trypy "%PY311%"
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
rem Download progress shows in this window; pip also writes its log to %LOG% (--log).
rem PyTorch build: cu128 if the NVIDIA driver supports CUDA 12.8+ (driver 570+; needed for RTX
rem 50-series), else cu126 (e.g. RTX 20/30/40 on an older driver). Override: set DQN_TORCH_CUDA=cu126
rem or cu128. Detection: nvidia-smi's driver version (its "CUDA Version" line is "CUDA UMD Version"
rem on newer drivers, so that text is only the fallback).
set "TORCH_CUDA=%DQN_TORCH_CUDA%"
if defined TORCH_CUDA goto havecuda
"%VPY%" -c "import re, shutil, subprocess; smi = shutil.which('nvidia-smi'); run = lambda *a: subprocess.run([smi, *a], capture_output=True, text=True).stdout if smi else ''; d = re.match(r'\s*(\d+)', run('--query-gpu=driver_version', '--format=csv,noheader')); m = re.search(r'CUDA[A-Za-z ]*Version:\s*(\d+)\.(\d+)', run()); ok = int(d.group(1)) >= 570 if d else bool(m) and (int(m.group(1)), int(m.group(2))) >= (12, 8); print('cu128' if ok else 'cu126')" > "%TEMP%\dqn_torch_cuda.txt" 2>> "%LOG%"
set /p TORCH_CUDA=<"%TEMP%\dqn_torch_cuda.txt"
if not defined TORCH_CUDA set "TORCH_CUDA=cu126"
:havecuda
echo ==== driver: >> "%LOG%"
nvidia-smi >> "%LOG%" 2>&1
rem torch 2.8.0 is the version all the paper runs were made with; it has cu126 and cu128 builds
echo [3/4] Installing PyTorch 2.8.0 (%TORCH_CUDA% build) - about 3 GB, may take a few minutes ...
echo torch build: %TORCH_CUDA% >> "%LOG%"
set "TORCH_PKGS=torch==2.8.0+%TORCH_CUDA% torchvision==0.23.0+%TORCH_CUDA%"
if "%MIRROR%"=="official" goto torchofficial
"%VPY%" -m pip install --upgrade pip %ALI_PIP% >> "%LOG%" 2>&1
rem The mirror limits each connection, so the two wheels are fetched over 8 connections by
rem fast_download.py (checked: size, zip CRCs, sha256 from download.pytorch.org if reachable) into
rem %TEMP%\dqn_wheels and installed from there. If that fails, pip downloads them itself.
"%VPY%" -c "import sys; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')" > "%TEMP%\dqn_cptag.txt" 2>> "%LOG%"
set /p CPTAG=<"%TEMP%\dqn_cptag.txt"
set "WHL_DIR=%TEMP%\dqn_wheels"
set "TORCH_WHL=torch-2.8.0+%TORCH_CUDA%-%CPTAG%-%CPTAG%-win_amd64.whl"
set "TV_WHL=torchvision-0.23.0+%TORCH_CUDA%-%CPTAG%-%CPTAG%-win_amd64.whl"
"%VPY%" fast_download.py %ALI%/pytorch-wheels/%TORCH_CUDA%/%TORCH_WHL% "%WHL_DIR%\%TORCH_WHL%" --sha256-index https://download.pytorch.org/whl/%TORCH_CUDA%/torch/ --log "%LOG%"
if errorlevel 1 goto torchpip
"%VPY%" fast_download.py %ALI%/pytorch-wheels/%TORCH_CUDA%/%TV_WHL% "%WHL_DIR%\%TV_WHL%" --sha256-index https://download.pytorch.org/whl/%TORCH_CUDA%/torchvision/ --log "%LOG%"
if errorlevel 1 goto torchpip
echo       installing the downloaded wheels ...
"%VPY%" -m pip install "%WHL_DIR%\%TORCH_WHL%" "%WHL_DIR%\%TV_WHL%" %ALI_PIP% --progress-bar on --log "%LOG%"
if errorlevel 1 goto torchpip
rmdir /s /q "%WHL_DIR%"
goto reqs
:torchpip
echo       multi-connection download failed - letting pip download from the mirror ...
echo ==== fast_download failed, pip from the mirror ==== >> "%LOG%"
"%VPY%" -m pip install %TORCH_PKGS% %ALI_PIP% -f %ALI%/pytorch-wheels/%TORCH_CUDA%/ --progress-bar on --log "%LOG%"
if not errorlevel 1 goto reqs
echo       the Aliyun mirror failed - trying download.pytorch.org ...
echo ==== torch from the mirror failed, retrying official ==== >> "%LOG%"
:torchofficial
"%VPY%" -m pip install --upgrade pip >> "%LOG%" 2>&1
"%VPY%" -m pip install %TORCH_PKGS% --index-url https://download.pytorch.org/whl/%TORCH_CUDA% --extra-index-url https://pypi.org/simple --progress-bar on --log "%LOG%"
if errorlevel 1 goto fail

:reqs
echo [4/4] Installing the rest of requirements.txt ...
if "%MIRROR%"=="official" goto reqsofficial
"%VPY%" -m pip install -r requirements.txt %ALI_PIP% --progress-bar on --log "%LOG%"
if not errorlevel 1 goto done
echo       the Aliyun mirror failed - trying pypi.org ...
echo ==== requirements from the mirror failed, retrying official ==== >> "%LOG%"
:reqsofficial
"%VPY%" -m pip install -r requirements.txt --progress-bar on --log "%LOG%"
if errorlevel 1 goto fail

:done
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
