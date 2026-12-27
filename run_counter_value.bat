@echo off
REM Counter value + fix for the buildings leak. Safe to leave running.
REM   1. repair buildings_taken / buildings_lost in the example files      (~10-20 min)
REM   2. counter value: which items raise win chance vs which enemy heroes  (~1-2 h)
REM   3. retrain the models that used the leaky buildings columns            (~10-12 h)
REM      gbm, gru_ctx, transformer, transformer_noenemy, transformer_blind,
REM      transformer_threat, transformer_threat_noenemy
REM   4. compare the retrained Transformers on counters                      (~30-60 min)
REM Steps 1-2 are the new results; you can close this window after step 2 if you need the PC
REM and start step 3 later. Progress for each step goes to logs\<step>.log.
REM If step 2 runs out of memory, change its line to add:  --p-other 0.1

setlocal
cd /d "%~dp0"
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
    call "%USERPROFILE%\anaconda3\Scripts\activate.bat" "%USERPROFILE%\anaconda3"
    call conda activate base
)
python -c "import torch, xgboost; print('PyTorch', torch.__version__, '| GPU available:', torch.cuda.is_available(), '| XGBoost', xgboost.__version__)"
if errorlevel 1 (
    echo Could not start Python with PyTorch and XGBoost. Edit the environment lines at the top of this file.
    pause
    exit /b 1
)
if not exist logs mkdir logs

call :run "repair buildings columns" "scripts\fix_buildings.py" fix_buildings
if errorlevel 1 (
    echo Stopping: the repair failed, and everything after it needs it - see logs\fix_buildings.log
    pause
    exit /b 1
)
call :run "counter value" "scripts\counter_value.py" counter_value

call :run "train gbm" "scripts\train_gbm.py" gbm
call :run "train gru_ctx" "scripts\train_seq.py --model gru_ctx" gru_ctx
call :run "train transformer" "scripts\train_seq.py --model transformer" transformer
call :run "train transformer_noenemy" "scripts\train_seq.py --model transformer_noenemy" transformer_noenemy
call :run "train transformer_blind" "scripts\train_seq.py --model transformer_blind" transformer_blind
call :run "train transformer_threat" "scripts\train_seq.py --model transformer_threat" transformer_threat
call :run "train transformer_threat_noenemy" "scripts\train_seq.py --model transformer_threat_noenemy" transformer_threat_noenemy
call :run "compare_counters" "scripts\compare_counters.py" compare_counters

echo.
echo [%date% %time%] All done. Counter value: results\counters\value\   Models: results\summary.csv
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
