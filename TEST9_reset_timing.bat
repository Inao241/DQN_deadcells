@echo off
rem Real-game measurement of the reset waits at 3x (~5 min, no training, no run folder touched):
rem 3 cycles with the current timing, then shorter waits. See probe_reset_timing.py.
rem Results: test_logs\TEST9_result.txt, test_logs\reset_timing\. Stop early: hold q (do NOT close this window).
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
set KMP_DUPLICATE_LIB_OK=TRUE
echo Click the Dead Cells window NOW (input method English).
python probe_reset_timing.py --game-speed 3
echo exit code %ERRORLEVEL% (0 = ok, 2 = q, 3 = game error)
echo The game stays at 3x until you restart it.
pause
