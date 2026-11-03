@echo off
rem Real-game check of the reset recovery (~5 min, no training, no run folder touched): R presses are
rem dropped on purpose, the player must still enter the Concierge door. See probe_reset_stability.py.
rem Start standing at the respawn point, left of the Concierge door.
rem Results: test_logs\TEST11_result.txt, test_logs\reset_stability_lose_r\sheet.png.
rem Stop early: hold q (do NOT close this window).
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
set KMP_DUPLICATE_LIB_OK=TRUE
echo Click the Dead Cells window NOW (input method English).
python probe_reset_stability.py --game-speed 3 --cycles 9 --lose-r
echo exit code %ERRORLEVEL% (0 = passed, 1 = failed, 2 = q, 3 = game error)
echo The game stays at 3x until you restart it.
pause
