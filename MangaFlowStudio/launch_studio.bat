@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

set "STUDIO_ROOT=%~dp0"
if "%STUDIO_ROOT:~-1%"=="\" set "STUDIO_ROOT=%STUDIO_ROOT:~0,-1%"
set "VENV_PY=%STUDIO_ROOT%\.venv\Scripts\python.exe"
set "PORT=8765"

echo ================================================================
echo   MangaFlowStudio - AI Manga Workbench Launcher
echo ================================================================

if not exist "%VENV_PY%" (
    echo [Error] Python virtual environment not found: "%VENV_PY%"
    echo Please run `uv sync` inside "%STUDIO_ROOT%" first.
    pause
    exit /b 1
)

"%VENV_PY%" -c "import webview" >nul 2>&1
if %errorlevel%==0 (
    echo [Launcher] Native Desktop Shell ^(pywebview^) detected.
    echo [Launcher] Starting MangaFlowStudio Desktop...
    "%VENV_PY%" "%STUDIO_ROOT%\desktop\desktop_app.py" %*
) else (
    echo [Launcher] pywebview not installed; starting Local Web Studio at http://127.0.0.1:%PORT%
    start "" /b cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:%PORT%"
    "%VENV_PY%" -m mangaflow_studio_core.daemon --host 127.0.0.1 --port %PORT% --mode server %*
)

endlocal
