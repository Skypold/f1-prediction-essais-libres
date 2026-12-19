@echo off
rem Double-clic : installe l'environnement au premier lancement, puis calcule et ouvre le rapport.
rem Options : lancer.bat --year 2025   |   lancer.bat --skip-extract
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist ".venv\Scripts\python.exe" (
  echo Premier lancement : installation de l'environnement Python...
  where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
  if not exist ".venv\Scripts\python.exe" (
    echo.
    echo Python 3.9 ou plus est requis : https://www.python.org/downloads/
    echo Pendant l'installation, cocher "Add python.exe to PATH".
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install --upgrade pip -q
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt -q || (echo Installation des paquets impossible. & pause & exit /b 1)
)

".venv\Scripts\python.exe" run.py %*
if errorlevel 1 pause
