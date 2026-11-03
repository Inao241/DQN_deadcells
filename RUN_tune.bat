@echo off
rem Tuning run: train ONE config x seed FROM SCRATCH, then eval final.pt and best.pt (20 episodes each).
rem Used to find settings that beat the boss before running the other seeds / the ablation.
rem Results: runs_tune\<config>_<speed>x<variant>\seed<k>   (separate from runs\, which holds the 5x runs)
rem Change the lines below, or pass them:  RUN_tune.bat <config> <seed> <steps> <speed>
rem VARIANT is a folder suffix for a different setting, e.g. set VARIANT=_win50 with
rem   set EXTRA=--reward-win-bonus 50   (any train_ablation.py options; a new VARIANT = a new run)
rem Re-run after q / a crash: training continues from resume.pt, finished parts are skipped.
rem The run keeps resume.pt, so it can be trained longer later (bigger STEPS + delete its DONE).
rem Before starting: Dead Cells in front, input method English, monitor on, screen unlocked.
rem The game stays at the new speed until you restart it.
set CONFIG=double_per_dueling
set SEED=0
set STEPS=150000
set SPEED=3
rem Enrage curriculum: a training episode starts with probability ENRAGE_PROB with the boss HP
rem written down to ENRAGE_FRAC of its max (enrages below 30%%). 0 = off. Eval always plays full fights.
set ENRAGE_PROB=0.5
set ENRAGE_FRAC=0.31
set VARIANT=_enr50
set EXTRA=
if not "%~1"=="" set CONFIG=%~1
if not "%~2"=="" set SEED=%~2
if not "%~3"=="" set STEPS=%~3
if not "%~4"=="" set SPEED=%~4
set RUN=runs_tune\%CONFIG%_%SPEED%x%VARIANT%\seed%SEED%

if "%CONFIG%"=="dqn" set FLAGS=--double 0 --per 0 --dueling 0
if "%CONFIG%"=="double" set FLAGS=--double 1 --per 0 --dueling 0
if "%CONFIG%"=="double_per" set FLAGS=--double 1 --per 1 --dueling 0
if "%CONFIG%"=="double_dueling" set FLAGS=--double 1 --per 0 --dueling 1
if "%CONFIG%"=="double_per_dueling" set FLAGS=--double 1 --per 1 --dueling 1
if not defined FLAGS (
  echo unknown config %CONFIG%
  pause
  exit /b 1
)

cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
if errorlevel 1 (
  echo could not activate the conda env DQN
  pause
  exit /b 1
)
set KMP_DUPLICATE_LIB_OK=TRUE

echo [1/3] train %CONFIG% seed %SEED% to %STEPS% steps at %SPEED%x, enrage start %ENRAGE_PROB% at %ENRAGE_FRAC% %EXTRA% into %RUN%
echo       progress from another window: python check_progress.py %RUN%
python train_ablation.py --run-dir %RUN% %FLAGS% --seed %SEED% --max-steps %STEPS% --game-speed %SPEED% --expect-player-hp 15482 --enrage-start-prob %ENRAGE_PROB% --enrage-start-frac %ENRAGE_FRAC% --keep-resume --run-label "%CONFIG% seed%SEED% %SPEED%x%VARIANT%" %EXTRA%
if errorlevel 1 goto failed
if not exist %RUN%\DONE goto failed

rem 2026-11-01 (author asleep): after training, auto_tune.py takes over: eval final.pt / best.pt of this run,
rem then try the next settings in auto_tune_plan.json until one wins >= pass_wins of 20 eval episodes,
rem then train the other seeds with those settings. Restart it later with RUN_paper.bat.
echo.
echo ==== training done: handing over to auto_tune.py (log: runs_tune\auto_log.txt, plan: auto_tune_plan.json) ====
python auto_tune.py
set OLDCODE=%ERRORLEVEL%
echo old auto_tune exit code %OLDCODE%
rem 2026-11-01 11:00: the old process exits (5 = plan says stop) after the evals of _enr50_lam025_win50;
rem then the new auto_tune.py (tune_plan.json, can extend a run) takes over. q (2) or a game error (3) stop here.
if "%OLDCODE%"=="2" goto failed
if "%OLDCODE%"=="3" goto failed
echo.
echo ==== starting the new auto_tune.py (plan: tune_plan.json, log: runs_tune\auto_log.txt) ====
python auto_tune.py
echo auto_tune exit code %ERRORLEVEL% (0 = all done, 2 = q, 3 = game / RunGuard error, 4 = no candidate left, 5 = plan says stop)
pause
exit /b 0

:failed
echo.
echo ==== stopped (exit code %ERRORLEVEL%; 2 = q, 3 = game / RunGuard error). Fix it, then run RUN_paper.bat to continue ====
pause
exit /b 1
