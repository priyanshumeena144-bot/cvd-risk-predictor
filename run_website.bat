@echo off
cd /d "%~dp0"
echo Starting CVD Risk Predictor Website...
echo Open http://127.0.0.1:5000 in your browser.
echo.
if exist "venv\Scripts\python.exe" (
    venv\Scripts\python.exe -m backend.app
) else (
    python -m backend.app
)
echo.
echo Server stopped. Press any key to close this window.
pause >nul
