@echo off
rem Basic tests, no game needed (run SETUP_env.bat first). Log: test_logs\run_tests.txt
rem   1. check_env.py : packages, CUDA, and (if Dead Cells is open) the HP reading
rem   2. pytest tests : unit tests of the baselines (replay buffer, n-step targets, ...)
rem   3. selftest.py  : the whole training / eval / analysis pipeline on a fake boss fight
setlocal
cd /d "%~dp0"
if not exist test_logs mkdir test_logs
set "LOG=test_logs\run_tests.txt"
call "%~dp0activate_env.bat"
if errorlevel 1 goto noenv
python -c "import sys; print('python:', sys.executable)"
echo ==== run_tests %date% %time% ==== > "%LOG%"

echo [1/3] check_env ...
python test_logs\check_env.py >> "%LOG%" 2>&1

echo [2/3] pytest tests ...
python -m pytest tests -q >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo [3/3] selftest.py - a few minutes ...
python selftest.py >> "%LOG%" 2>&1
if errorlevel 1 goto fail

echo.
echo PASS - see %LOG%. selftest_runs\ and selftest_analysis\ can be deleted.
pause
exit /b 0

:noenv
echo no Python env found - run SETUP_env.bat first.
pause
exit /b 1

:fail
echo.
echo FAIL - see %LOG%
pause
exit /b 1
