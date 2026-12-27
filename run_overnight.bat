@echo off
REM Overnight training: runs each model one after another.
REM   1. transformer_noenemy, 4 epochs (to pair with the 4-epoch transformer you already have)
REM   2-4. transformer_noenemy, transformer, gru_ctx, 6 epochs each
REM Double-click this file, or run it from a Command Prompt / Anaconda Prompt.
REM Progress for each model is written to logs\<model>_6ep.log

setlocal
cd /d "%~dp0"

REM --- Python environment -----------------------------------------------------
REM Uses your Anaconda "base" environment. If you installed PyTorch in a different
REM environment, put its name after "conda activate" below (e.g. conda activate deadlock).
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

REM --- Keep the earlier 4-epoch runs (the 6-epoch runs overwrite these names) ---
for %%M in (transformer gru_ctx) do (
    if exist models\%%M.pt if not exist models\%%M_4ep.pt copy /y models\%%M.pt models\%%M_4ep.pt >nul
    if exist results\%%M_val.json if not exist results\%%M_4ep_val.json copy /y results\%%M_val.json results\%%M_4ep_val.json >nul
    if exist results\%%M_test.json if not exist results\%%M_4ep_test.json copy /y results\%%M_test.json results\%%M_4ep_test.json >nul
)

REM --- The runs, in order ------------------------------------------------------
REM 4-epoch ablation first; its files are then renamed to ..._4ep so the 6-epoch run keeps them apart
echo.
echo [%date% %time%] Starting transformer_noenemy (4 epochs) - progress in logs\transformer_noenemy_4ep.log
python scripts\train_seq.py --model transformer_noenemy > logs\transformer_noenemy_4ep.log 2>&1
if errorlevel 1 (
    echo [%date% %time%]   transformer_noenemy 4 epochs FAILED - see logs\transformer_noenemy_4ep.log. Moving on.
) else (
    echo [%date% %time%]   transformer_noenemy 4 epochs finished.
    copy /y models\transformer_noenemy.pt models\transformer_noenemy_4ep.pt >nul
    copy /y results\transformer_noenemy_val.json results\transformer_noenemy_4ep_val.json >nul
    copy /y results\transformer_noenemy_test.json results\transformer_noenemy_4ep_test.json >nul
)

call :run transformer_noenemy
call :run transformer
call :run gru_ctx

echo.
echo [%date% %time%] All runs finished. Results are in results\summary.csv
pause
exit /b 0

:run
echo.
echo [%date% %time%] Starting %1 (6 epochs) - progress in logs\%1_6ep.log
python scripts\train_seq.py --model %1 --epochs 6 > logs\%1_6ep.log 2>&1
if errorlevel 1 (
    echo [%date% %time%]   %1 FAILED - see logs\%1_6ep.log. Moving on to the next run.
) else (
    echo [%date% %time%]   %1 finished.
)
exit /b 0
