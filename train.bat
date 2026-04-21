@echo off
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "print('ok')" >nul 2>nul
    if errorlevel 1 (
        echo Existujici .venv nefunguje. Smaz slozku .venv a spust setup.bat znovu.
        pause
        exit /b 1
    )
) else (
    echo Virtualni prostredi neexistuje. Spoustim setup...
    call setup.bat
    if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" src\train_model.py
pause
