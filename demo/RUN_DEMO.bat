@echo off
rem Starts the CoNSA class demo: asks for a robot and a request, runs CoNSA and the physics,
rem then shows the result with voices. Press Esc to close a live window.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run SETUP_ONCE.bat first.
  pause
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
"%PY%" check_env.py || (pause & exit /b 1)
"%PY%" class_demo.py %*
pause
