@echo off
cd /d "%~dp0"
echo Starting CardioGuard AI Website on port 5000...
if exist "venv\Scripts\python.exe" (
    start "CardioGuard AI Server" cmd /c "venv\Scripts\python.exe -m backend.app"
) else (
    start "CardioGuard AI Server" cmd /c "python -m backend.app"
)
echo Waiting for TensorFlow & Flask to initialize...
timeout /t 15 /nobreak >nul
echo.
echo Opening temporary public HTTPS tunnel with localhost.run...
echo Keep this window open and copy the https:// URL shown below.
echo.
ssh -o StrictHostKeyChecking=accept-new -R 80:localhost:5000 nokey@localhost.run
pause
