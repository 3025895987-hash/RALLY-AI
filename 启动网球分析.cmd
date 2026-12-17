@echo off
setlocal
chcp 65001 >nul
title RALLY AI
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1" %*
set "RALLY_EXIT=%ERRORLEVEL%"
if not defined RALLY_NO_PAUSE pause
exit /b %RALLY_EXIT%
