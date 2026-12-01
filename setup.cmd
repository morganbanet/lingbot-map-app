@echo off
rem One-time setup of the model worker. Creates its own WSL distro
rem (Ubuntu-24.04), installs AMD's ROCm libraries and PyTorch in it, and
rem downloads LingBot-Map 2.0 and its weights. Roughly 12 GB of downloads and
rem 30 GB on disk. Safe to run again: finished steps are skipped.
setlocal
set "DISTRO=Ubuntu-24.04"

wsl -d %DISTRO% -u root -- true >nul 2>nul
if not errorlevel 1 goto :have_distro
echo Installing the %DISTRO% WSL distro...
wsl --install %DISTRO% --no-launch
if errorlevel 1 goto :failed
:have_distro

rem Where WSL sees this folder, e.g. /mnt/c/Users/me/PhoneMapper.
set "HERE="
for /f "usebackq delims=" %%i in (`wsl -d %DISTRO% -u root -- wslpath -a "%~dp0."`) do set "HERE=%%i"
if not defined HERE goto :failed

echo.
echo Step 1 of 2: AMD ROCm libraries (about 5 GB to download)...
wsl -d %DISTRO% -u root -- bash "%HERE%/scripts/setup-root.sh"
if errorlevel 1 goto :failed

echo.
echo Step 2 of 2: PyTorch, LingBot-Map 2.0 and its weights (about 7 GB to download)...
wsl -d %DISTRO% -u mapper -- bash "%HERE%/scripts/setup-worker.sh"
if errorlevel 1 goto :failed

echo.
echo Setup finished. Run start.cmd to open Phone Mapper.
exit /b 0

:failed
echo.
echo Setup did not finish. The messages above say which step failed; it is safe
echo to run setup.cmd again once the cause is fixed.
exit /b 1
