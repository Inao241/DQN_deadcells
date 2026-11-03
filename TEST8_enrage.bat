@echo off
rem Real-game check of the enrage curriculum at 3x (~10 min): 900 training steps where EVERY episode
rem starts with the boss HP written down to 31%. Results: runs_pilot\enrage3x (not used for anything else).
rem WATCH THE GAME: after the reset the boss HP bar should drop to ~31%, and after the first hits
rem (below 30%) the boss should enrage. Also check the first reset at 3x walks into the boss room.
rem Stop early: hold q (do NOT close this window).
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
set KMP_DUPLICATE_LIB_OK=TRUE
echo Click the Dead Cells window NOW (input method English).
python train_ablation.py --run-dir runs_pilot\enrage3x --max-steps 900 --game-speed 3 --expect-player-hp 15482 --enrage-start-prob 1 --enrage-start-frac 0.31 --fresh
echo exit code %ERRORLEVEL% (0 = ok, 2 = q, 3 = game / RunGuard error)
echo.
python check_progress.py runs_pilot\enrage3x --group 5
echo.
echo Look for: "enrage-start episodes", start ~0.31 and NO "WARNING: enrage start: wrote boss HP ..." above.
echo hits/step: ~0.12 = the enraged rate seen at 5x (after enrage), ~0.02 = the normal rate.
echo The game stays at 3x until you restart it.
pause
