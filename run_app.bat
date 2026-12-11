@echo off
cd /d "%~dp0"
echo Starting Cardiovascular Risk Predictor...
echo.
python -m streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true
echo.
echo Streamlit stopped. Press any key to close this window.
pause >nul
