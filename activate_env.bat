@echo off
rem Activates the Python env for the RUN_*.bat files: call "%~dp0activate_env.bat" (errorlevel 1 = none found).
rem   1. .venv\ next to this file (made by SETUP_env.bat)
rem   2. else the Anaconda env DQN (older setups)
rem No setlocal here: the activation has to stay in the caller's environment.
set KMP_DUPLICATE_LIB_OK=TRUE
if exist "%~dp0.venv\Scripts\activate.bat" (
  call "%~dp0.venv\Scripts\activate.bat"
  exit /b 0
)
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
  call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
  if errorlevel 1 exit /b 1
  exit /b 0
)
echo No Python env found: double-click SETUP_env.bat first (it makes .venv\).
exit /b 1
