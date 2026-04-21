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

if not exist "models\steam_recommendations_model.joblib" (
    echo Model neexistuje. Nejprve ho natrenuji z dat v data\steam_games_data.csv.
    %PY_CMD% src\train_model.py
    if errorlevel 1 exit /b 1
)

%PY_CMD% src\web_app.py
if errorlevel 1 pause
