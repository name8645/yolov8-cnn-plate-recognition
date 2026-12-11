@echo off
rem ============================================================
rem  One-click runner: detect -> color -> segment -> recognize
rem    run.bat                      recognize demo image
rem    run.bat data\scenes          recognize a directory
rem    run.bat data\scenes --debug  recognize + dump debug crops
rem    run.bat --doctor             environment / data / weights check
rem  NOTE: keep this file ASCII-only. Chinese text in .bat can be
rem        garbled by cmd's code page and break path handling.
rem  NOTE: avoid multi-line if(...) blocks here - cmd loses delayed
rem        expansion of !VAR! on the line right after a closing paren.
rem ============================================================
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"

:find_py
set "PY="
if exist "D:\Anaconda3\python.exe" set "PY=D:\Anaconda3\python.exe"
if not defined PY set "PY=python"
"%PY%" -c "pass" >nul 2>nul
if errorlevel 1 goto no_python

rem ---------- 1. interpreter ----------
echo [1/3] Python: %PY%
"%PY%" -c "import sys;print('      version',sys.version.split()[0])"

rem ---------- 2. dependencies ----------
echo [2/3] Checking dependencies ...
"%PY%" -c "import torch, torchvision, cv2, numpy, PIL" >nul 2>nul
if not errorlevel 1 goto deps_ok
echo       missing packages, installing from requirements.txt ...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :fail
goto deps_done

:deps_ok
echo       core packages present

:deps_done
"%PY%" -c "import ultralytics" >nul 2>nul
if not errorlevel 1 echo       ultralytics present (YOLO detection on)
if errorlevel 1 echo       ultralytics missing (detection falls back to HSV)

rem ---------- 3. run ----------
if /i "%~1"=="--doctor" goto doctor

set "TARGET=%~1"
if "%TARGET%"=="" set "TARGET=data\demo\Car.jpg"
echo [3/3] recognize: %TARGET%
"%PY%" cli.py recognize --image "%TARGET%" %2 %3 %4 %5
if errorlevel 1 goto :fail
goto done

:doctor
echo [3/3] doctor
"%PY%" cli.py doctor
if errorlevel 1 goto :fail
goto done

:done
echo.
echo ============================================================
echo  Done. Debug crops (with --debug) go to runs\debug
echo ============================================================
pause
exit /b 0

:no_python
echo [ERROR] Python not found.
echo         Install Python 3.10+ or put D:\Anaconda3\python.exe in place.
goto :fail

:fail
echo.
echo [FAILED] see the error above.
pause
exit /b 1
