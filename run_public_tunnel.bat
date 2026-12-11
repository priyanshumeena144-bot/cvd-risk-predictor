@echo off
cd /d "%~dp0"
echo Starting Cardiovascular Risk Predictor on port 8501...
start "CVD Risk Predictor" python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
echo.
echo Opening a temporary public tunnel with localhost.run...
echo Keep this window open. Copy the https:// URL shown below.
echo.
ssh -o StrictHostKeyChecking=accept-new -R 80:localhost:8501 nokey@localhost.run
pause
