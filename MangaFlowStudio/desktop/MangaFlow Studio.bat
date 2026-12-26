@echo off
chcp 65001 >nul
setlocal
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "STUDIO_ROOT=%%~fI"

echo [MangaFlowStudio] Launching native desktop studio...
if exist "%STUDIO_ROOT%\.venv\Scripts\python.exe" (
    "%STUDIO_ROOT%\.venv\Scripts\python.exe" "%STUDIO_ROOT%\desktop\desktop_app.py" %*
) else (
    uv run --project "%STUDIO_ROOT%" python "%STUDIO_ROOT%\desktop\desktop_app.py" %*
)
endlocal
