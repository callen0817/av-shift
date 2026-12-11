@echo off
setlocal
echo ============================================================================
echo  AV Shift - Install Revit 2024-2027 "AV Tools" Ribbon Extension (pyRevit)
echo ============================================================================
set "REPO_DIR=%~dp0"
if "%REPO_DIR:~-1%"=="\" set "REPO_DIR=%REPO_DIR:~0,-1%"

setx AV_SHIFT_ROOT "%REPO_DIR%" >nul
echo [OK] Set AV_SHIFT_ROOT=%REPO_DIR%

set "PYREVIT_EXT=%APPDATA%\pyRevit\Extensions\AV Shift.extension"
if exist "%PYREVIT_EXT%" rmdir /S /Q "%PYREVIT_EXT%"
xcopy /E /I /Y "%REPO_DIR%\AV Tools.extension" "%PYREVIT_EXT%" >nul
echo [OK] Installed AV Tools.tab -> Scan2BIM.panel -> AV Shift into:
echo      %PYREVIT_EXT%
echo.
echo Open Revit 2024-2027 and click pyRevit -> Reload (or restart Revit).
echo If an "AV Tools" ribbon already exists, AV Shift is added to it automatically.
echo Otherwise, the "AV Tools" ribbon is created automatically.
pause
