@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run pwsh -File stralith\compile.ps1 first.
  exit /b 1
)
".venv\Scripts\python.exe" -X utf8 -m stralith %*
exit /b %errorlevel%
