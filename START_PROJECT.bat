

@echo off
title Medical Imaging AI Launcher
cd /d "%~dp0"

call "venv\Scripts\activate.bat"

start "Streamlit Server" cmd /k "python -m streamlit run app.py --server.port 8501"

timeout /t 8 /nobreak >nul

start "" "http://localhost:8501"

exit
