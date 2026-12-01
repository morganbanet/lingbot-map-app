@echo off
rem Start Phone Mapper, building it first if needed.
rem Extra arguments are passed to the app, e.g.  start.cmd --mock
if exist "%~dp0bin\PhoneMapper.exe" goto :run
call "%~dp0app\build.cmd" || exit /b 1
:run
start "" "%~dp0bin\PhoneMapper.exe" %*
