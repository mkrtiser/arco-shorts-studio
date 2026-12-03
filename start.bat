@echo off
cd /d "%~dp0"
set "SHORTS_FACTORY_USER_LAUNCHED=1"
set "ARCO_SETUP_REQUIRED="
if not exist ".venv\.shorts_factory_ready" set "ARCO_SETUP_REQUIRED=1"
if not defined ARCO_SETUP_REQUIRED (
  ".venv\Scripts\python.exe" -c "from importlib.metadata import version; from pathlib import Path; import re; required = re.search(r'(?m)^yt-dlp\[default\]>=(\d+)\.(\d+)\.(\d+)', Path('requirements.txt').read_text(encoding='utf-8')); current = tuple(map(int, version('yt-dlp').split('.')[:3])); version('yt-dlp-ejs'); raise SystemExit(current < tuple(map(int, required.groups())))" >nul 2>&1
  if errorlevel 1 set "ARCO_SETUP_REQUIRED=1"
)
if defined ARCO_SETUP_REQUIRED (
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
  if errorlevel 1 (
    pause
    exit /b 1
  )
)

".venv\Scripts\python.exe" -m shorts_factory.web_app
if errorlevel 1 pause
