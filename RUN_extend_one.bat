@echo off
rem Extend ONE finished 80k run to a longer budget (default: double_per_dueling seed 0 -> 150000).
rem Change the three lines below, or pass them:  RUN_extend_one.bat <config> <seed> <steps>
rem   e.g.  RUN_extend_one.bat double_per 0 150000
rem What it does (extend_runs.py): copies runs\<config>\seed<k> to runs_long\<config>\seed<k> (runs\ is
rem not changed), continues training from its resume.pt with the run's own settings (reward, 5x speed...),
rem then evaluates final.pt and best.pt of the longer run (20 episodes each).
rem Re-run after q / a crash: it continues where it stopped; finished parts are skipped.
rem Before starting: Dead Cells in front, input method English, monitor on, screen unlocked.
set CONFIG=double_per_dueling
set SEED=0
set STEPS=150000
if not "%~1"=="" set CONFIG=%~1
if not "%~2"=="" set SEED=%~2
if not "%~3"=="" set STEPS=%~3

cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
if errorlevel 1 (
  echo could not activate the conda env DQN
  pause
  exit /b 1
)
set KMP_DUPLICATE_LIB_OK=TRUE

echo extend %CONFIG% seed %SEED% to %STEPS% steps
echo progress from another window: python check_progress.py runs_long\%CONFIG%\seed%SEED%
python extend_runs.py --configs %CONFIG% --seeds %SEED% --max-steps %STEPS%
if errorlevel 1 goto failed

echo.
echo ==== done: runs_long\%CONFIG%\seed%SEED% (log: runs_long\queue_log.txt) ====
pause
exit /b 0

:failed
echo.
echo ==== stopped (exit code %ERRORLEVEL%; 5 = could not resume). See runs_long\queue_log.txt, fix, then run this file again ====
pause
exit /b 1
