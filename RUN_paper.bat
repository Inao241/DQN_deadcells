@echo off
rem All training for the paper, in order (2026-11-18: re-run without the enrage curriculum):
rem   [1/3] random baseline, 20 episodes (runs_tune\random_3x\seed0; no training, so unaffected)
rem   [2/3] run_experiments.py: double_per_dueling, double_per, dqn, double x seeds 0-3
rem         (runs_paper\), ~4.4 h per run incl. the 20-episode evals of final.pt and best.pt
rem         (eval.csv, eval_best.csv; 11-20: best.pt added, final.pt stays the main result), ~72 h
rem   [3/3] RUN_baselines.bat: random, dqn, rainbow (= paper agent), btr, ppo x seeds 0-2,
rem         seed-major (runs_baselines\), ~5 h per run
rem The enrage-curriculum (enr50) runs of 11-02..11-18 are in runs_enr50\ (not used by the paper).
rem Re-run the same file after q / a crash: finished parts are skipped, unfinished ones continue.
rem Before leaving it overnight:
rem   - keep the monitor ON and the screen UNLOCKED (dim the monitor if you need it dark)
rem   - Dead Cells running, in the game at the start of the boss fight path, input method English
rem Logs: runs_paper\queue_log.txt, runs_baselines\queue_log.txt
rem Check a run while it trains (another window): python check_progress.py runs_paper\double_per_dueling\seed0
rem
rem Step 2 order: within each seed the configs run in ABL_CONFIGS order (seed-major: all configs
rem for seed 0, then seed 1, ...), so a stopped queue still leaves complete seeds.
set ABL_CONFIGS=double_per_dueling double_per dqn double
set ABL_SEEDS=0 1 2 3
set GAME_SPEED=3
set MAX_STEPS=150000
set PLAYER_HP=15482
rem The paper's settings (= configs\common.yaml for the baselines). No enrage curriculum since 11-18:
rem with it, 31%%-boss-HP starts were won by plain attacking and did not carry over to full fights.
set PAPER_ARGS=--keep-resume --enrage-start-prob 0 --reward-lambda 0.25 --reward-win-bonus 50 --capacity 30000 --train-every 2
set RANDOM_DIR=runs_tune\random_3x\seed0

cd /d "%~dp0"
call "%~dp0activate_env.bat"
if errorlevel 1 (
  echo could not activate the Python env - run SETUP_env.bat first
  pause
  exit /b 1
)
python -c "import sys; print('python:', sys.executable)"

echo [1/3] random baseline
if exist "%RANDOM_DIR%\EVAL_DONE" goto baseline_done
python evaluate.py --random --run-dir %RANDOM_DIR% --episodes 20 --seed 0 --game-speed %GAME_SPEED% --expect-player-hp %PLAYER_HP%
if exist "%RANDOM_DIR%\EVAL_DONE" goto baseline_done
echo.
echo ==== random baseline did not finish. Fix the game and run this file again ====
pause
exit /b 1
:baseline_done

echo.
echo [2/3] ablation queue at %GAME_SPEED%x, %MAX_STEPS% steps (skips what is already done)
python run_experiments.py --runs-root runs_paper --game-speed %GAME_SPEED% --configs %ABL_CONFIGS% --random-baseline 0 --eval-best 1 --max-steps %MAX_STEPS% --seeds %ABL_SEEDS% --expect-player-hp %PLAYER_HP% "--extra=%PAPER_ARGS%"
rem Not "if errorlevel 1": a crash code such as 0xC000041D is negative and would pass it
if not "%ERRORLEVEL%"=="0" goto queue_failed

echo.
echo [3/3] baselines (skips what is already done)
call RUN_baselines.bat nopause
if not "%ERRORLEVEL%"=="0" goto baselines_failed

echo.
echo ==== all done: runs_paper\queue_log.txt, runs_baselines\queue_log.txt ====
pause
exit /b 0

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
