@echo off
setlocal enabledelayedexpansion
title FormCoach - Android Simulator Launcher

set "SDK=%LOCALAPPDATA%\Android\Sdk"
set "ANDROID_HOME=%SDK%"
set "ANDROID_SDK_ROOT=%SDK%"
set "PATH=C:\src\flutter\bin;%SDK%\platform-tools;%SDK%\emulator;%PATH%"

echo ========================================================
echo   FormCoach Android Simulator Launcher (Pixel 6 API 34)
echo ========================================================
echo.

if not exist "%SDK%\emulator\emulator.exe" (
    echo [ERROR] Android Emulator not found at %SDK%\emulator\emulator.exe
    pause
    exit /b 1
)

taskkill /F /IM qemu-system-x86_64.exe >nul 2>&1
taskkill /F /IM emulator.exe >nul 2>&1

echo [1/3] Starting FormCoach_Pixel Android Emulator (Hardware GPU + 3GB RAM)...
start "FormCoach Pixel 6" "%SDK%\emulator\emulator.exe" -avd FormCoach_Pixel -gpu host -camera-front webcam0 -camera-back virtualscene

echo [2/3] Waiting for Pixel 6 simulator to finish booting (20-40s on clean boot)...
"%SDK%\platform-tools\adb.exe" wait-for-device
:waitboot
set "BOOT="
for /f "delims=" %%i in ('"%SDK%\platform-tools\adb.exe" shell getprop sys.boot_completed 2^>nul') do set "BOOT=%%i"
if not "!BOOT!"=="1" (
    timeout /t 2 /nobreak >nul
    goto waitboot
)

echo [3/3] Forwarding port 8000 and launching FormCoach app on Pixel 6...
"%SDK%\platform-tools\adb.exe" reverse tcp:8000 tcp:8000 >nul 2>&1
if exist "%~dp0formcoach\build\app\outputs\flutter-apk\app-debug.apk" (
    "%SDK%\platform-tools\adb.exe" install -r "%~dp0formcoach\build\app\outputs\flutter-apk\app-debug.apk" >nul 2>&1
)
"%SDK%\platform-tools\adb.exe" shell am start -n com.formcoach.formcoach/.MainActivity

echo.
echo ========================================================
echo   FormCoach is now running on the Pixel 6 simulator!
echo   Backend URL inside app: http://10.0.2.2:8000
echo ========================================================
echo.
pause
