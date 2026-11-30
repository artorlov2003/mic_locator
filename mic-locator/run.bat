@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -m micarray_sim.app %*
if %errorlevel% neq 0 pause