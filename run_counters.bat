@echo off
REM Counter analysis: trains the blind Transformer, then runs both analyses.
REM Progress for each step is written to logs\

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

call :run "train transformer_blind" "scripts\train_seq.py --model transformer_blind" transformer_blind
call :run "analyze_counters" "scripts\analyze_counters.py" analyze_counters
call :run "compare_counters" "scripts\compare_counters.py" compare_counters

echo.
echo [%date% %time%] All done. Results are in results\counters\
pause
exit /b 0

:run
echo.
echo [%date% %time%] Starting %~1 - progress in logs\%3.log
python %~2 > logs\%3.log 2>&1
if errorlevel 1 (
    echo [%date% %time%]   %~1 FAILED - see logs\%3.log. Moving on.
) else (
    echo [%date% %time%]   %~1 finished.
)
exit /b 0
