@echo off
rem Starts the server of this folder. The options of start-nibbler.ps1 pass through; NIBBLER_NO_PAUSE=1 leaves out the pause.
title Start Nibbler
set "NIBBLER_PS=powershell.exe"
pwsh -NoProfile -Command exit >nul 2>nul && set "NIBBLER_PS=pwsh"
"%NIBBLER_PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-nibbler.ps1" %*
set "NIBBLER_EXIT=%errorlevel%"
echo.
if not defined NIBBLER_NO_PAUSE if not "%NIBBLER_EXIT%"=="0" pause
exit /b %NIBBLER_EXIT%
