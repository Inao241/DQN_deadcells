@echo off
rem Progress of everything RUN_paper.bat trains, refreshed every 60 s (paper_progress.py; only reads files).
rem Opening this window takes the focus from Dead Cells: click the game again right away, the agent's keys
rem only reach the window in front.
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
python paper_progress.py --watch 60
pause
