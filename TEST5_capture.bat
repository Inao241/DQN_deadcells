@echo off
rem Real-game check of the screen-capture recovery (lib/GetScreen.py).
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
set KMP_DUPLICATE_LIB_OK=TRUE
echo [1/2] selftest (fake game, ~1 min) ...
python selftest.py > test_logs\selftest.txt 2>&1
findstr /C:"PASS - pipeline works" test_logs\selftest.txt >nul || (
  echo selftest FAILED - see test_logs\selftest.txt
  pause
  exit /b 1
)
echo selftest passed.
echo.
echo [2/2] 600-step real-game run. Click the Dead Cells window now.
echo       After the first episode has started: press Win+L, wait ~15 s, log back in,
echo       click the Dead Cells window again. Expect "SCREEN CAPTURE LOST ..." then
echo       "screen capture recovered after N s", that episode logged as capture_lost,
echo       and the run continuing normally.
if exist runs_pilot\capture600 ren runs_pilot\capture600 capture600_old_%RANDOM%
python train_ablation.py --run-dir runs_pilot\capture600 --max-steps 600 --expect-player-hp 15482
echo.
echo ==== exit code %ERRORLEVEL% (0 = OK, 3 = RunGuard / game error, 4 = wrong conda env) ====
findstr /C:"capture_lost" runs_pilot\capture600\episodes.csv >nul && echo capture_lost episode found in episodes.csv || echo NO capture_lost episode in episodes.csv
pause
