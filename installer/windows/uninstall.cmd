@echo off
rem Removes the server of this folder, this file too. The options of uninstall.ps1 pass through; NIBBLER_NO_PAUSE=1
rem leaves out the pause.
title Uninstall Nibbler
set "NIBBLER_PS=powershell.exe"
pwsh -NoProfile -Command exit >nul 2>nul && set "NIBBLER_PS=pwsh"
set "NIBBLER_HERE=%~dp0"
cd /d "%TEMP%"
rem One block to the end: cmd reads it whole, so it can finish when this file is gone. "(goto) 2>nul" leaves the batch
rem file without reading it again, and "cmd /c exit" hands on the exit code.
(
    "%NIBBLER_PS%" -NoProfile -ExecutionPolicy Bypass -File "%NIBBLER_HERE%uninstall.ps1" %*
    if errorlevel 1 (set "NIBBLER_FAIL=1") else (set "NIBBLER_FAIL=")
    echo.
    if not defined NIBBLER_NO_PAUSE pause
    if defined NIBBLER_FAIL ((goto) 2>nul & cmd /c exit 1) else ((goto) 2>nul & cmd /c exit 0)
)
