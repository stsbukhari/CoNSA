@echo off
rem Saves sample videos to the "out" folder without opening a window (a backup for class).
rem Takes a while: each video is drawn frame by frame.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please run SETUP_ONCE.bat first.
  pause
  exit /b 1
)
set "PY=.venv\Scripts\python.exe"
"%PY%" check_env.py || (pause & exit /b 1)
rem the same request twice: wrong the first time, then corrected from episodic memory
"%PY%" class_demo.py --robot ur5 --index 0 --memory forget --view talk --person P1 --no-window
"%PY%" class_demo.py --robot ur5 --index 0 --memory keep --view both --person P1 --no-window
"%PY%" class_demo.py --robot baxter --text "I want to write a note." --time morning --scene "pen,cup,apple,book,remote" --wanted pen --memory off --view talk --person P4 --no-window
"%PY%" class_demo.py --robot mybuddy --index 7 --memory off --view talk --person P2 --no-window
pause
