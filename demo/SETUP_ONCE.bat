@echo off
rem One-time setup of the CoNSA class demo on Windows.
rem It makes a ".venv" folder here. If your Python already has packages (mujoco, numpy, ...),
rem the .venv sees them and keeps their versions; it adds only what is missing, inside .venv.
rem Then it downloads the robot meshes, the drawn person and the voices (about 150 MB, once).
cd /d "%~dp0"
set "PYBASE="
if exist "C:\Python313\python.exe" set "PYBASE=C:\Python313\python.exe"
if not defined PYBASE for /f "delims=" %%P in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PYBASE=%%P"
if not defined PYBASE for /f "delims=" %%P in ('python -c "import sys;print(sys.executable)" 2^>nul') do set "PYBASE=%%P"
if not defined PYBASE (
  echo Python was not found. Install Python 3.10 to 3.13 from python.org, tick "Add python.exe to PATH", and run this again.
  pause
  exit /b 1
)
echo Using %PYBASE%
if not exist ".venv\Scripts\python.exe" "%PYBASE%" -m venv --system-site-packages .venv
if errorlevel 1 (echo Could not create .venv. & pause & exit /b 1)
rem keep every package your Python already has at its current version
"%PYBASE%" -m pip freeze --exclude-editable | findstr /v /c:" @ " > "%TEMP%\consa_demo_constraints.txt"
".venv\Scripts\python.exe" -m pip install -c "%TEMP%\consa_demo_constraints.txt" -e .. -r requirements.txt
if errorlevel 1 (echo Installing into .venv did not finish. See the text above. & pause & exit /b 1)
".venv\Scripts\python.exe" get_assets.py
if errorlevel 1 (echo Downloading the drawings did not finish. Run SETUP_ONCE.bat again. & pause & exit /b 1)
".venv\Scripts\python.exe" check_env.py
echo.
echo Setup finished. Start the demo with RUN_DEMO.bat
pause
