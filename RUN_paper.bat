@echo off
rem All training for the paper (2026-11-02; [4/4] added 2026-11-06), in order:
rem   [1/4] random baseline, 20 episodes (runs_tune\random_3x\seed0)
rem   [2/4] auto_tune.py: double_per_dueling seeds 1-3 from tune_plan.json (runs_tune\), ~14 h
rem   [3/4] run_experiments.py: double_per, dqn, double x seeds 0-3 (runs_paper\), ~56 h
rem   [4/4] RUN_baselines.bat: random, dqn, rainbow (= paper agent), btr, ppo x seeds 0-2,
rem         seed-major (runs_baselines\), ~6 h per run
rem Re-run the same file after q / a crash: finished parts are skipped, unfinished ones continue.
rem Before leaving it overnight:
rem   - keep the monitor ON and the screen UNLOCKED (dim the monitor if you need it dark)
rem   - Dead Cells running, in the game at the start of the boss fight path, input method English
rem Logs: runs_tune\auto_log.txt, runs_paper\queue_log.txt. Status of [2/4]: runs_tune\AUTO_STATUS.json
rem Check a run while it trains (another window): python check_progress.py runs_paper\double_per\seed0
rem
rem Step 3 order: within each seed the configs run in ABL_CONFIGS order (seed-major: all configs
rem for seed 0, then seed 1, ...), so a stopped queue still leaves complete seeds.
set ABL_CONFIGS=double_per dqn double
set ABL_SEEDS=0 1 2 3
set GAME_SPEED=3
set MAX_STEPS=150000
set PLAYER_HP=15482
rem The paper's settings: keep equal to the args of _enr50_lam025_win50_buf30k_te2 in tune_plan.json.
set PAPER_ARGS=--keep-resume --enrage-start-prob 0.5 --enrage-start-frac 0.31 --reward-lambda 0.25 --reward-win-bonus 50 --capacity 30000 --train-every 2
set RANDOM_DIR=runs_tune\random_3x\seed0

cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
if errorlevel 1 (
  echo could not activate the conda env DQN
  pause
  exit /b 1
)
set KMP_DUPLICATE_LIB_OK=TRUE
python -c "import sys; print('python:', sys.executable)"

echo [1/4] random baseline
if exist "%RANDOM_DIR%\EVAL_DONE" goto baseline_done
python evaluate.py --random --run-dir %RANDOM_DIR% --episodes 20 --seed 0 --game-speed %GAME_SPEED% --expect-player-hp %PLAYER_HP%
if exist "%RANDOM_DIR%\EVAL_DONE" goto baseline_done
echo.
echo ==== random baseline did not finish. Fix the game and run this file again ====
pause
exit /b 1
:baseline_done

echo.
echo [2/4] double_per_dueling seeds from tune_plan.json
python auto_tune.py
rem Not "if errorlevel 1": a crash code such as 0xC000041D is negative and would pass it
if not "%ERRORLEVEL%"=="0" goto tune_failed

echo.
echo [3/4] ablation queue at %GAME_SPEED%x, %MAX_STEPS% steps (skips what is already done)
python run_experiments.py --runs-root runs_paper --game-speed %GAME_SPEED% --configs %ABL_CONFIGS% --random-baseline 0 --max-steps %MAX_STEPS% --seeds %ABL_SEEDS% --expect-player-hp %PLAYER_HP% "--extra=%PAPER_ARGS%"
if not "%ERRORLEVEL%"=="0" goto queue_failed

echo.
echo [4/4] baselines (skips what is already done)
call RUN_baselines.bat nopause
if not "%ERRORLEVEL%"=="0" goto baselines_failed

echo.
echo ==== all done: runs_tune\auto_log.txt, runs_paper\queue_log.txt, runs_baselines\queue_log.txt ====
pause
exit /b 0

:tune_failed
echo.
echo ==== auto_tune stopped (exit code %ERRORLEVEL%; 2 = q, 3 = game / RunGuard error, 4 = no candidate left, 5 = plan says stop), ablation queue NOT started. Fix it and run this file again ====
pause
exit /b 1

:baselines_failed
echo.
echo ==== baseline queue stopped. Fix the game and run this file again ====
pause
exit /b 1

:queue_failed
echo.
echo ==== ablation queue stopped (exit code %ERRORLEVEL%). Fix the game and run this file again ====
pause
exit /b 1
