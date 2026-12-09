@echo off
setlocal
cd /d "%~dp0"
py -3.11 --version
if errorlevel 1 goto :nopy
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto :fail
)
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
".venv\Scripts\python.exe" -c "import tensorflow, cv2, numpy, serial; print('Environment OK')"
if errorlevel 1 goto :fail
echo.
echo SUCCESS: setup complete. Copy your model and labels here, then run 02_Run_Camera.bat.
pause
exit /b 0
:nopy
echo Python 3.11 was not found. Install it first, then run this file again.
pause
exit /b 1
:fail
echo.
echo Setup failed. Send a screenshot of the error above.
pause
exit /b 1
