@echo off
rem 5x pilot: selftest, then 3000 steps at 5x on the real game, then a report vs the 2x pilot.
rem Before: Dead Cells running at the start of the boss fight path, input method English (not Chinese).
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
set KMP_DUPLICATE_LIB_OK=TRUE
echo [1/3] selftest (fake game, ~1 min) ...
python selftest.py > test_logs\selftest.txt 2>&1
findstr /C:"PASS - pipeline works" test_logs\selftest.txt >nul || (
  echo selftest FAILED - see test_logs\selftest.txt
  pause
  exit /b 1
)
echo selftest passed.
echo.
echo [2/3] 3000 steps at 5x into runs_pilot\speed5_3000. Click the Dead Cells window NOW.
echo       Watch the first reset: does the character walk into the boss room and does preflight say OK?
echo       Stop early: hold q, do NOT close this window.
python train_ablation.py --run-dir runs_pilot\speed5_3000 --max-steps 3000 --game-speed 5 --expect-player-hp 15482 --fresh
echo pilot exit code %ERRORLEVEL% (0 = ok, 2 = q, 3 = game / RunGuard error)
echo.
echo [3/3] report: 5x pilot vs the 2x pilot (also in test_logs\speed5_report.txt)
python pilot_report.py runs_pilot\speed5_3000 runs_pilot\pilot3000 > test_logs\speed5_report.txt 2>&1
type test_logs\speed5_report.txt
echo.
echo The game stays at 5x until you restart it.
pause
