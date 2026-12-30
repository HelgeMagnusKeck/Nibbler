@echo off
rem Installs or updates the server, or adds a model to it. The options of install.ps1 pass through; NIBBLER_NO_PAUSE=1 leaves out the pause.
title Install Nibbler
set "NIBBLER_PS=powershell.exe"
pwsh -NoProfile -Command exit >nul 2>nul && set "NIBBLER_PS=pwsh"
"%NIBBLER_PS%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set "NIBBLER_EXIT=%errorlevel%"
echo.
if not defined NIBBLER_NO_PAUSE pause
exit /b %NIBBLER_EXIT%
