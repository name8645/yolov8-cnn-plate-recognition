@echo off
rem ============================================================
rem  One-click runner for plate_system
rem    run.bat                       recognize ..\src\Car.jpg
rem    run.bat src\plateData300\images\green_138.jpg
rem    run.bat ..\src\plateData300\test\yellow
rem  First run trains both models automatically if weights are missing.
rem  NOTE: keep ASCII-only and avoid multi-line if(...) blocks here -
rem        cmd loses !VAR! expansion on the line right after a closing paren.
rem ============================================================
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"

set "PY="
if exist "D:\Anaconda3\python.exe" set "PY=D:\Anaconda3\python.exe"
if not defined PY set "PY=python"
"%PY%" -c "pass" >nul 2>nul
if errorlevel 1 goto no_python

echo [1/3] Python: %PY%

echo [2/3] Checking weights ...
if exist "weights\color_net.pth" goto color_ok
echo       color_net.pth missing, training color classifier ...
"%PY%" train_color.py
if errorlevel 1 goto fail
:color_ok
if exist "weights\char_net.pth" goto char_ok
echo       char_net.pth missing, training character recognizer ...
"%PY%" train_char.py
if errorlevel 1 goto fail
:char_ok
echo       weights ready

echo [3/3] Running pipeline ...
if "%~1"=="" goto default_img
"%PY%" run.py --image %*
goto done

:default_img
"%PY%" run.py

:done
if errorlevel 1 goto fail
exit /b 0

:no_python
echo [ERROR] Python not found.
echo         Install Python 3.10+ or put D:\Anaconda3\python.exe in place.
goto fail

:fail
echo.
echo [FAILED] see the error above.
pause
exit /b 1
