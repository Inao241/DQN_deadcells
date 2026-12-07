@echo off
rem The paper's experiments in the lockstep env (RLBridge mod, --backend mod): random baseline, the
rem ablation queue (same configs / seeds / settings as RUN_paper.bat), then the baselines.
rem Results go to runs_mod\ and runs_baselines_mod\ (never mixed with the old real-time runs).
rem Re-run this file after q / a crash: finished runs (DONE) are skipped, unfinished ones resume.
rem Stopping with q (type q + Enter in this window) also closes the game.
rem A game error (exit code 3: the game crashed, a reset failed, ...) restarts the game and resumes
rem by itself, up to MAX_RESTARTS times; the game's crash report is copied to %ABL_ROOT%\crashes\.
rem Needs: Steam running and logged in to the account that owns Dead Cells (closing Steam or
rem switching accounts kills the game). The game window may be covered, but not closed.
set ABL_CONFIGS=double_per_dueling double_per dqn double dqn_per
set ABL_SEEDS=0 1 2 3
set MAX_STEPS=180000
set PLAYER_HP=15482
set ABL_ROOT=runs_mod
set PAPER_ARGS=--enrage-start-prob 0 --reward-lambda 0.25 --reward-win-bonus 50 --capacity 30000 --train-every 2 --snapshot-from 150000
set SNAP_EVALS=3
set SNAP_EPISODES=10
set BASE_ALGOS=random dqn rainbow btr ppo
set BASE_SEEDS=0 1 2
set BACKEND=--backend mod --mod-port 5555
set MAX_RESTARTS=100
rem the game folder with DCCM installed (dcmod\README.md): the user env var DEAD_CELLS_GAME_PATH
rem that the mod build uses too, else the path on the author's PC
set DC_GAME=C:\code\DQN_deadcell\DeadCellsMod
if defined DEAD_CELLS_GAME_PATH set DC_GAME=%DEAD_CELLS_GAME_PATH%
set GAME_ERR=%DC_GAME%\coremod\core\host\last_error.txt

cd /d "%~dp0"
call "%~dp0activate_env.bat"
if errorlevel 1 (
  echo could not activate the Python env - run SETUP_env.bat first
  pause
  exit /b 1
)
set RESTARTS=0

echo [0/3] starting Dead Cells with the RLBridge mod
tasklist | find /i "DeadCellsModding.exe" >nul
if errorlevel 1 goto launch_game
goto run_queue

:launch_game
powershell -ExecutionPolicy Bypass -File dcmod\rebuild_and_launch.ps1 -NoBuild -Game "%DC_GAME%"
if errorlevel 1 (
  echo ==== the modded game did not start - is Steam running? Fix it, then run this file again ====
  pause
  exit /b 1
)

:run_queue
echo [1/3] random baseline
if exist "%ABL_ROOT%\random\seed0\EVAL_DONE" goto baseline_done
python evaluate.py --random --run-dir %ABL_ROOT%\random\seed0 --episodes 20 --seed 0 --expect-player-hp %PLAYER_HP% %BACKEND%
set RC=%ERRORLEVEL%
if exist "%ABL_ROOT%\random\seed0\EVAL_DONE" goto baseline_done
if "%RC%"=="3" goto game_error
goto queue_failed
:baseline_done

echo.
echo [2/3] ablation queue, %MAX_STEPS% steps (skips what is already done)
python run_experiments.py --runs-root %ABL_ROOT% --configs %ABL_CONFIGS% --random-baseline 0 --eval-best 1 --eval-snapshots %SNAP_EVALS% --snapshot-episodes %SNAP_EPISODES% --max-steps %MAX_STEPS% --seeds %ABL_SEEDS% --expect-player-hp %PLAYER_HP% %BACKEND% "--extra=%PAPER_ARGS%"
set RC=%ERRORLEVEL%
if "%RC%"=="3" goto game_error
if not "%RC%"=="0" goto queue_failed

echo.
echo [3/3] baselines (skips what is already done)
python run_baselines.py --algos %BASE_ALGOS% --seeds %BASE_SEEDS% --runs-root runs_baselines_mod %BACKEND%
set RC=%ERRORLEVEL%
if "%RC%"=="3" goto game_error
if not "%RC%"=="0" goto queue_failed

echo.
echo ==== all done (%RESTARTS% game restarts): %ABL_ROOT%\queue_log.txt, runs_baselines_mod\queue_log.txt ====
pause
exit /b 0

:game_error
set /a RESTARTS+=1
if %RESTARTS% GTR %MAX_RESTARTS% goto queue_failed
if not exist "%ABL_ROOT%\crashes" mkdir "%ABL_ROOT%\crashes"
rem keep the crash report if the game wrote a new one (the file is overwritten by the next crash)
powershell -NoProfile -Command "$f='%GAME_ERR%'; if ((Test-Path $f) -and ((Get-Date) - (Get-Item $f).LastWriteTime).TotalMinutes -lt 10) { Copy-Item $f ('%ABL_ROOT%\crashes\last_error_' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.txt') }"
>> "%ABL_ROOT%\crashes\restarts.txt" echo %DATE% %TIME% game error, restart %RESTARTS% of %MAX_RESTARTS%
echo.
echo ==== game error: restarting the game (%RESTARTS%/%MAX_RESTARTS%), then resuming ====
powershell -NoProfile -Command "Start-Sleep 5"
goto launch_game

:queue_failed
echo.
rem stopped with q: close the game too (resume.pt is already saved; the next start relaunches the game)
if not "%RC%"=="2" goto after_close
echo closing Dead Cells ...
powershell -NoProfile -Command "Get-Process DeadCellsModding -ErrorAction SilentlyContinue | Stop-Process -Force -Confirm:$false"
:after_close
echo ==== stopped (exit code %RC%; 2 = q, 3 = game error, %RESTARTS% restarts so far). If the game is gone, check Steam, then run this file again ====
pause
exit /b 1
