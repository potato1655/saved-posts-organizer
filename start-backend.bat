@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\uvicorn.exe" (
    echo [ERROR] Python virtual environment not found at ".venv\Scripts\uvicorn.exe".
    echo Run: python -m venv .venv ^&^& .\.venv\Scripts\pip install -r backend\requirements.txt
    pause
    exit /b 1
)

netstat -ano | findstr /R /C:":8765 .*LISTENING" >nul
if %errorlevel%==0 (
    echo [INFO] Port 8765 is already listening. Backend may already be running.
    echo        Health check: http://127.0.0.1:8765/health
    pause
    exit /b 1
)

echo ============================================================
echo  Saved Posts Organizer - Local Backend
echo  URL:       http://127.0.0.1:8765
echo  API Docs:  http://127.0.0.1:8765/docs
echo  API Token: %~dp0backend\data\.api_token
echo  Auto-reload: enabled (watches backend\app\*.py)
echo  Press Ctrl+C to stop. Live logs appear below:
echo ============================================================
echo.

cd /d "%~dp0backend"
"..\.venv\Scripts\uvicorn.exe" app.main:app --host 127.0.0.1 --port 8765 --reload --reload-dir "%~dp0backend\app"

if errorlevel 1 (
    echo.
    echo [ERROR] Backend exited with an error.
    pause
)
