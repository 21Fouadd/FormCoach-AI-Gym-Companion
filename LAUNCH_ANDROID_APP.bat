@echo off
title FormCoach - Android Simulator Launcher
set "SDK=%LOCALAPPDATA%\Android\Sdk"
set "PATH=C:\src\flutter\bin;%SDK%\platform-tools;%SDK%\emulator;%PATH%"

echo ========================================================
echo   FormCoach Android Simulator Launcher (Pixel 6 API 34)
echo ========================================================
echo.
echo [1/2] Starting FormCoach_Pixel Android Emulator (with webcam)...
start "" "%SDK%\emulator\emulator.exe" -avd FormCoach_Pixel -camera-front webcam0 -camera-back webcam0 -no-boot-anim

echo [2/2] Waiting for emulator to boot, then launching FormCoach...
"%SDK%\platform-tools\adb.exe" wait-for-device
:waitboot
for /f "delims=" %%i in ('"%SDK%\platform-tools\adb.exe" shell getprop sys.boot_completed 2^>nul') do set BOOT=%%i
if not "%BOOT%"=="1" (
    timeout /t 2 /nobreak >nul
    goto waitboot
)

cd /d "%~dp0formcoach"
C:\src\flutter\bin\flutter.bat run -d emulator-5554
pause
