@echo off
rem Build Phone Mapper with the Visual Studio C++ compiler. No CMake needed.
rem   build.cmd          build bin\PhoneMapper.exe
rem   build.cmd test     also build and run the unit tests
rem   build.cmd clean    delete intermediate files (third-party code is rebuilt)
setlocal
set "APP=%~dp0"
set "BUILD=%APP%build"
set "BIN=%APP%..\bin"

if /i "%~1"=="clean" goto :clean

where cl >nul 2>nul
if not errorlevel 1 goto :have_compiler
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto :no_compiler
set "VSDIR="
rem Via a file: the "(x86)" in the path breaks a for /f command substitution.
"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\phone-mapper-vs.txt"
set /p VSDIR=<"%TEMP%\phone-mapper-vs.txt"
del "%TEMP%\phone-mapper-vs.txt" >nul 2>nul
if not defined VSDIR goto :no_compiler
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
:have_compiler

if not exist "%BUILD%" mkdir "%BUILD%"
if not exist "%BIN%" mkdir "%BIN%"
pushd "%BUILD%"

set TP=..\third_party
set INCLUDES=/I%TP%\imgui /I%TP%\imgui\backends /I%TP%\mongoose /I%TP%\qrcodegen /I%TP%\stb /I%TP%\json
rem Mongoose: built-in TLS 1.3 with AES-GCM (the cipher every TLS 1.3 client must
rem support; its default, ChaCha20, is refused by some), and room for large
rem point-cloud messages.
set DEFINES=/DMG_TLS=MG_TLS_BUILTIN /DMG_ENABLE_CHACHA20=0 /DMG_MAX_RECV_SIZE=67108864 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX /DWIN32_LEAN_AND_MEAN /D_WIN32_WINNT=0x0A00
set COMMON=/nologo /c /MP /O2 /MT /utf-8 /EHsc %DEFINES% %INCLUDES%
set APPFLAGS=/W3 /wd4146 /std:c++20 /DUNICODE /D_UNICODE
set LIBS=opengl32.lib gdi32.lib user32.lib shell32.lib comdlg32.lib ole32.lib ws2_32.lib iphlpapi.lib crypt32.lib ncrypt.lib bcrypt.lib advapi32.lib dwmapi.lib imm32.lib

rem Third-party code changes rarely, so it is compiled once into deps.lib.
if exist deps.lib goto :have_deps
echo Building third-party libraries...
cl %COMMON% /W0 /std:c++20 %TP%\imgui\imgui.cpp %TP%\imgui\imgui_draw.cpp %TP%\imgui\imgui_tables.cpp %TP%\imgui\imgui_widgets.cpp %TP%\imgui\backends\imgui_impl_win32.cpp %TP%\imgui\backends\imgui_impl_opengl3.cpp %TP%\qrcodegen\qrcodegen.cpp ..\src\stb_impl.cpp || goto :failed
cl %COMMON% /W0 /TC %TP%\mongoose\mongoose.c || goto :failed
lib /nologo /out:deps.lib imgui.obj imgui_draw.obj imgui_tables.obj imgui_widgets.obj imgui_impl_win32.obj imgui_impl_opengl3.obj qrcodegen.obj stb_impl.obj mongoose.obj || goto :failed
:have_deps

set CORE=..\src\scan.cpp ..\src\platform.cpp ..\src\net.cpp ..\src\viewer.cpp ..\src\gl.cpp
set CORE_OBJ=scan.obj platform.obj net.obj viewer.obj gl.obj

echo Building Phone Mapper...
cl %COMMON% %APPFLAGS% %CORE% ..\src\main.cpp || goto :failed
link /nologo /SUBSYSTEM:WINDOWS /out:"%BIN%\PhoneMapper.exe" main.obj %CORE_OBJ% deps.lib %LIBS% || goto :failed
echo Built "%BIN%\PhoneMapper.exe"

if /i not "%~1"=="test" goto :done
cl %COMMON% %APPFLAGS% ..\src\tests.cpp || goto :failed
link /nologo /SUBSYSTEM:CONSOLE /out:tests.exe tests.obj %CORE_OBJ% deps.lib %LIBS% || goto :failed
"%BUILD%\tests.exe" || goto :failed

:done
popd
exit /b 0

:failed
popd
echo BUILD FAILED
exit /b 1

:no_compiler
echo Visual Studio with the "Desktop development with C++" workload is required.
exit /b 1

:clean
if exist "%BUILD%" rmdir /s /q "%BUILD%"
echo Cleaned.
exit /b 0
