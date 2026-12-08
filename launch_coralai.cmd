@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 goto directory_error
set "CORALAI_LAUNCH_PYTHON=%CORALAI_PYTHON%"
if not defined CORALAI_LAUNCH_PYTHON set "CORALAI_LAUNCH_PYTHON=%CD%\.venv-novelty\Scripts\python.exe"
if not exist "%CORALAI_LAUNCH_PYTHON%" goto setup_error
if defined CORALAI_PYTHON goto launch
if not exist ".venv-novelty\.coralai_setup_complete.json" goto setup_error
:launch
set "PYTHONUTF8=1"
"%CORALAI_LAUNCH_PYTHON%" -m scripts.coralai_gui %*
set "CORALAI_LAUNCH_RESULT=%ERRORLEVEL%"
popd
if not "%CORALAI_LAUNCH_RESULT%"=="0" pause
exit /b %CORALAI_LAUNCH_RESULT%
:setup_error
echo Windows setup is missing or incomplete.
echo From PowerShell in this repository run: py -3.11 -m scripts.setup_windows
echo For an existing verified environment set CORALAI_PYTHON to its full Scripts\python.exe path.
popd
pause
exit /b 1
:directory_error
echo Could not open the repository directory.
pause
exit /b 1
