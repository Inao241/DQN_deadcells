@echo off
rem Real-game check of the shortened 3x reset (~11 min, no training, no run folder touched): 50 real
rem resets in a row, as training does them. See probe_reset_stability.py.
rem Results: test_logs\TEST10_result.txt, test_logs\reset_stability\sheet.png.
rem Stop early: hold q (do NOT close this window).
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
set KMP_DUPLICATE_LIB_OK=TRUE
echo Click the Dead Cells window NOW (input method English).
python probe_reset_stability.py --game-speed 3 --cycles 50
echo exit code %ERRORLEVEL% (0 = passed, 1 = failed, 2 = q, 3 = game error)
echo The game stays at 3x until you restart it.
pause
