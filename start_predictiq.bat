@echo off
cd /d "%~dp0"

REM 1. Ensure XAMPP MySQL (port 3306) is running
netstat -ano | findstr ":3306 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    if exist "C:\xampp1\mysql\bin\mysqld.exe" (
        start "XAMPP MySQL" /MIN "C:\xampp1\mysql\bin\mysqld.exe" --defaults-file="C:\xampp1\mysql\bin\my.ini" --standalone
    ) else if exist "C:\xampp\mysql\bin\mysqld.exe" (
        start "XAMPP MySQL" /MIN "C:\xampp\mysql\bin\mysqld.exe" --defaults-file="C:\xampp\mysql\bin\my.ini" --standalone
    ) else if exist "D:\xampp\mysql\bin\mysqld.exe" (
        start "XAMPP MySQL" /MIN "D:\xampp\mysql\bin\mysqld.exe" --defaults-file="D:\xampp\mysql\bin\my.ini" --standalone
    ) else (
        echo [PredictIQ] Please start MySQL in XAMPP Control Panel first!
        pause
        exit /b 1
    )

    for /L %%i in (1,1,15) do (
        timeout /t 1 /nobreak >nul
        netstat -ano | findstr ":3306 " | findstr "LISTENING" >nul 2>&1
        if not errorlevel 1 goto :mysql_ready
    )
)

:mysql_ready
REM 2. Start Django server on port 8000 if not already running
netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    start "PredictIQ Server" cmd /k ""%~dp0venv\Scripts\python.exe" manage.py runserver 127.0.0.1:8000"
    for /L %%i in (1,1,25) do (
        timeout /t 1 /nobreak >nul
        netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul 2>&1
        if not errorlevel 1 goto :server_ready
    )
)

:server_ready
REM 3. Open PredictIQ Login page once server is ready
start "" "http://127.0.0.1:8000/login/"
