@echo off
setlocal
cd /d "%~dp0"

set "HF_HUB_DISABLE_TELEMETRY=1"
set "DO_NOT_TRACK=1"
set "ANONYMIZED_TELEMETRY=false"

if not exist "venv\Scripts\python.exe" (
    echo [ULTRON] Virtual environment not found at "%~dp0venv".
    echo [ULTRON] Please run setup first:
    echo   python -m venv venv
    echo   venv\Scripts\pip install -r requirements.txt
    echo   venv\Scripts\pip install --no-deps faster-whisper==1.2.1
    pause
    exit /b 1
)

echo [ULTRON] Launching local HUD...
"venv\Scripts\python.exe" "main.py" %*
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ULTRON] Exited with code %EXIT_CODE%. Check logs\ultron.log for details.
    pause
)
endlocal
exit /b %EXIT_CODE%
