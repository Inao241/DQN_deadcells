@echo off
rem Real-game check of quit -> continue (train_ablation.py saves resume.pt and re-running continues).
rem Runs unattended: --stop-at-step 700 does exactly what holding q does, in the middle of episode 1.
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
set KMP_DUPLICATE_LIB_OK=TRUE
echo [1/3] selftest (fake game, ~2 min) ...
python selftest.py > test_logs\selftest.txt 2>&1
findstr /C:"PASS - pipeline works" test_logs\selftest.txt >nul || (
  echo selftest FAILED - see test_logs\selftest.txt
  pause
  exit /b 1
)
echo selftest passed.
echo.
echo [2/3] real-game run in runs_pilot\resume1500, stopped automatically at step 700
echo       (= pressing q). Click the Dead Cells window now, then leave it alone.
echo       Expect "quit: ending this episode ...", the character dies, then
echo       "saved resume.pt ... re-run the same command to continue" and exit code 2.
if exist runs_pilot\resume1500 ren runs_pilot\resume1500 resume1500_old_%RANDOM%
python train_ablation.py --run-dir runs_pilot\resume1500 --max-steps 1500 --expect-player-hp 15482 --resume-every 1 --stop-at-step 700
echo ==== exit code %ERRORLEVEL% (2 = stopped like q, expected here) ====
echo.
echo [3/3] Same command without --stop-at-step. Expect "resuming: episode 1, step 700, ..."
echo       and the run finishing (exit code 0).
python train_ablation.py --run-dir runs_pilot\resume1500 --max-steps 1500 --expect-player-hp 15482 --resume-every 1
echo ==== exit code %ERRORLEVEL% (0 = finished) ====
python -c "import json; s = json.load(open(r'runs_pilot\resume1500\summary.json')); ok = s['stop_reason'] == 'budget' and s['resumes'] == 1; print('TEST6', 'PASSED' if ok else 'FAILED', s)"
pause
