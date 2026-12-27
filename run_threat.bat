@echo off
REM All-in-one: threat features + enemy-information experiments. Safe to leave running.
REM   1. rebuild the training examples with per-player souls / level / kills  (~1-1.5 h)
REM   2. train transformer_blind                                              (~1.5 h)
REM   3. train transformer_threat                                             (~1.5 h)
REM   4. train transformer_threat_noenemy                                     (~1.5 h)
REM   5. counter analysis on the data                                         (minutes)
REM   6. compare all Transformers on counters                                 (~30-60 min)
REM Progress for each step goes to logs\<step>.log. If a step fails, the rest still run
REM (except the threat models, which need step 1).

setlocal
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
    call conda activate base
)
python -c "import torch; print('PyTorch', torch.__version__, '| GPU available:', torch.cuda.is_available())"
if errorlevel 1 (
    echo Could not start Python with PyTorch. Edit the environment lines at the top of this file.
    pause
    exit /b 1
)
if not exist logs mkdir logs

set REBUILT=1
call :run "rebuild examples" "scripts\build_examples.py --force" build_examples
if errorlevel 1 set REBUILT=0

call :run "train transformer_blind" "scripts\train_seq.py --model transformer_blind" transformer_blind
if "%REBUILT%"=="1" (
    call :run "train transformer_threat" "scripts\train_seq.py --model transformer_threat" transformer_threat
    call :run "train transformer_threat_noenemy" "scripts\train_seq.py --model transformer_threat_noenemy" transformer_threat_noenemy
) else (
    echo Skipping the threat models: the example rebuild failed - see logs\build_examples.log
)
call :run "analyze_counters" "scripts\analyze_counters.py" analyze_counters
call :run "compare_counters" "scripts\compare_counters.py" compare_counters

echo.
echo [%date% %time%] All done. Model results: results\summary.csv   Counter results: results\counters\
pause
exit /b 0

:run
echo.
echo [%date% %time%] Starting %~1 - progress in logs\%3.log
python %~2 > logs\%3.log 2>&1
if errorlevel 1 (
    echo [%date% %time%]   %~1 FAILED - see logs\%3.log. Moving on.
    exit /b 1
)
echo [%date% %time%]   %~1 finished.
exit /b 0
