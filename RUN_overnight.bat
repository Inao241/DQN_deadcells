@echo off
rem One click before leaving the PC: selftest -> unattended quit/resume test (TEST6) -> full experiment queue.
rem Before starting: Dead Cells running at 2x like for RUN_paper.bat, the character NOT standing alive
rem in the boss fight, monitor ON and screen UNLOCKED the whole time.
rem Results: test_logs\selftest.txt, test_logs\TEST6_result.txt, runs\queue_log.txt
cd /d "%~dp0"
call "%USERPROFILE%\anaconda3\Scripts\activate.bat" DQN
if errorlevel 1 (
  echo could not activate the conda env DQN
  pause
  exit /b 1
)
set KMP_DUPLICATE_LIB_OK=TRUE
if not exist test_logs mkdir test_logs
echo [1/3] selftest (fake game, ~3 min) ...
python selftest.py > test_logs\selftest.txt 2>&1
findstr /C:"PASS - pipeline works" test_logs\selftest.txt >nul || (
  echo selftest FAILED - see test_logs\selftest.txt. Queue NOT started.
  echo selftest FAILED, queue not started > test_logs\TEST6_result.txt
  pause
  exit /b 1
)
echo selftest passed.
echo.
echo [2/3] TEST6: real-game run stopped automatically at step 700 (= pressing q), then continued.
if exist runs_pilot\resume1500 ren runs_pilot\resume1500 resume1500_old_%RANDOM%
python train_ablation.py --run-dir runs_pilot\resume1500 --max-steps 1500 --expect-player-hp 15482 --resume-every 1 --stop-at-step 700
echo ==== exit code %ERRORLEVEL% (2 expected) ====
python train_ablation.py --run-dir runs_pilot\resume1500 --max-steps 1500 --expect-player-hp 15482 --resume-every 1
echo ==== exit code %ERRORLEVEL% (0 expected) ====
python -c "import json, time; s = json.load(open(r'runs_pilot\resume1500\summary.json')); ok = s['stop_reason'] == 'budget' and s['resumes'] == 1; r = 'TEST6 %%s %%s %%s' %% ('PASSED' if ok else 'FAILED', time.strftime('%%Y-%%m-%%d %%H:%%M'), s); print(r); open(r'test_logs\TEST6_result.txt', 'w').write(r + '\n')"
echo.
echo [3/3] full experiment queue (runs whatever TEST6 said; see runs\queue_log.txt)
python run_experiments.py --max-steps 80000 --seeds 0 1 2 --expect-player-hp 15482 --extra=--keep-resume
echo.
echo ==== queue exit code %ERRORLEVEL% (0 = all done; see runs\queue_log.txt) ====
pause
