@echo off
rem Baselines for the paper (train.py, see BASELINES.md), seed-major: seed 0 of every algorithm,
rem then seed 1, then seed 2. "rainbow" = the paper's agent (Double+PER+Dueling) re-run under the
rem shared eval protocol, so its learning curve is comparable with the baselines.
rem Re-run this file after q / a crash: finished runs (DONE) are skipped, unfinished ones resume.
rem Before leaving it overnight: monitor ON, screen UNLOCKED, Dead Cells running at the start of the
rem boss fight path, input method English. Log: runs_baselines\queue_log.txt
set BASE_ALGOS=random dqn rainbow btr ppo
set BASE_SEEDS=0 1 2

cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
if errorlevel 1 (
  echo could not activate the conda env DQN
  pause
  exit /b 1
)
set KMP_DUPLICATE_LIB_OK=TRUE
python run_baselines.py --algos %BASE_ALGOS% --seeds %BASE_SEEDS% --plan
python run_baselines.py --algos %BASE_ALGOS% --seeds %BASE_SEEDS%
if not "%ERRORLEVEL%"=="0" goto failed
echo.
echo ==== baselines done: runs_baselines\queue_log.txt, then: python plot_results.py ====
if not "%~1"=="nopause" pause
exit /b 0

:failed
echo.
echo ==== baseline queue stopped (exit code %ERRORLEVEL%; 2 = q, 3 = game / RunGuard error). Fix it and run this file again ====
if not "%~1"=="nopause" pause
exit /b 1
