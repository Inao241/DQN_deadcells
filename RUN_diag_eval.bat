@echo off
rem Re-evaluate finished runs to get the step logs (Q-values, boss hits) that evaluate.py writes
rem since 2026-11-23, for analyze_qvalues.py. The paper's own evals (eval.csv, eval_best.csv) are
rem not touched: these go under the tag "diag" (eval_diag*.csv) and "best_diag" (eval_best_diag*.csv).
rem
rem   RUN_diag_eval.bat                    final.pt of every run, then best.pt of every run
rem   RUN_diag_eval.bat final              final.pt only
rem   RUN_diag_eval.bat best               best.pt only
rem   RUN_diag_eval.bat both runs_long     another runs folder (default runs_paper)
rem
rem Only runs whose training is done (EVAL_DONE) are evaluated; finished diag evals are skipped,
rem so after q or a game error just run this file again. 20 episodes each (~13 min at 3x).
rem Before starting: Dead Cells in front, input method English, monitor on, screen unlocked.
setlocal
set WHICH=both
set ROOT=runs_paper
set EPISODES=20
if not "%~1"=="" set WHICH=%~1
if not "%~2"=="" set ROOT=%~2

cd /d "%~dp0"
call "%~dp0activate_env.bat"
if errorlevel 1 (
  pause
  exit /b 1
)

if /i not "%WHICH%"=="best" (
  for /d %%C in (%ROOT%\*) do for /d %%S in (%%C\seed*) do (
    call :one "%%S" final.pt diag EVAL_DIAG_DONE
    if errorlevel 1 goto failed
  )
)
if /i not "%WHICH%"=="final" (
  for /d %%C in (%ROOT%\*) do for /d %%S in (%%C\seed*) do (
    call :one "%%S" best.pt best_diag EVAL_BEST_DIAG_DONE
    if errorlevel 1 goto failed
  )
)

echo.
echo ==== done. Analysis: ====
python analyze_qvalues.py --runs-root %ROOT% --tag diag --out analysis_%ROOT%_diag
python analyze_qvalues.py --runs-root %ROOT% --tag best_diag --out analysis_%ROOT%_best_diag
echo reports: analysis_%ROOT%_diag\qvalue_report.md, analysis_%ROOT%_best_diag\qvalue_report.md
pause
exit /b 0

rem :one <run dir> <checkpoint> <tag> <done file>
:one
if not exist "%~1\EVAL_DONE" exit /b 0
if not exist "%~1\%~2" exit /b 0
if exist "%~1\%~4" (
  echo skip %~1 %~2 ^(already done^)
  exit /b 0
)
echo.
echo ==== %~1  %~2  -^> tag %~3 ====
python evaluate.py --run-dir "%~1" --checkpoint %~2 --tag %~3 --episodes %EPISODES%
exit /b %ERRORLEVEL%

:failed
echo.
echo ==== stopped (exit code %ERRORLEVEL%: 2 = you pressed q, 3 = game error). Fix, then run this file again ====
pause
exit /b 1
