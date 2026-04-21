@echo off
cd /d "%~dp0"

set PY_CMD=

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "print('ok')" >nul 2>nul
    if errorlevel 1 (
        echo Existujici .venv nefunguje. Smaz slozku .venv a spust setup.bat znovu.
        pause
        exit /b 1
    )
) else (
    where py >nul 2>nul
    if not errorlevel 1 (
        set PY_CMD=py -3
    ) else (
        where python >nul 2>nul
        if not errorlevel 1 (
            set PY_CMD=python
        )
    )

    if "%PY_CMD%"=="" (
        echo Python nebyl nalezen. Nainstaluj Python 3 a spust setup.bat znovu.
        pause
        exit /b 1
    )

    echo Vytvarim virtualni prostredi...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo Virtualni prostredi se nepodarilo vytvorit.
        pause
        exit /b 1
    )
)

echo Instaluji knihovny...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo Hotovo.
pause
