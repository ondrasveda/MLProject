@echo off
cd /d "%~dp0"

set PY_CMD=
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "print('ok')" >nul 2>nul
    if not errorlevel 1 (
        set PY_CMD=".venv\Scripts\python.exe"
    )
)

if "%PY_CMD%"=="" (
    where py >nul 2>nul
    if not errorlevel 1 (
        set PY_CMD=py -3
    ) else (
        where python >nul 2>nul
        if not errorlevel 1 (
            set PY_CMD=python
        )
    )
)

if "%PY_CMD%"=="" (
    echo Python nebyl nalezen. Spust setup.bat nebo nainstaluj Python 3.
    pause
    exit /b 1
)

%PY_CMD% src\compare_models.py
if errorlevel 1 pause

echo.
echo Report je ulozeny v reports\MODEL_COMPARISON.md
echo Hezci HTML report je ulozeny v reports\model_comparison.html
echo Testovane modely jsou ulozene v models\compared_models
pause
