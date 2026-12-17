@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
)
if not exist .venv\Scripts\python.exe (
  echo Chua cai Python. Tai tai https://www.python.org/downloads/ va chon "Add python.exe to PATH".
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
  echo Cai thu vien bi loi. Chup man hinh loi nay lai.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py
pause
