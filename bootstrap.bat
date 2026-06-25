@echo off
SETLOCAL

echo ==============================================================
echo 🚀 Initializing Broad Federated ML Infrastructure Pipeline
echo ==============================================================

echo 🔍 Checking Python version compatibility...
set "PY_CMD=python"
set "PYVER="
py -3.11 --version >nul 2>&1
if %ERRORLEVEL% equ 0 set "PY_CMD=py -3.11"
py -3.12 --version >nul 2>&1
if %ERRORLEVEL% equ 0 set "PY_CMD=py -3.12"

for /f "delims=" %%A in ('%PY_CMD% -c "import sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor))"') do set "PYVER=%%A"
echo Python interpreter selected: %PY_CMD% (%PYVER%)
if not "%PYVER%"=="3.11" if not "%PYVER%"=="3.12" (
    echo ⚠️ Python 3.11/3.12 not found. Attempting automatic install...
    where winget >nul 2>&1
    if %ERRORLEVEL% equ 0 (
        winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements
    ) else (
        powershell -NoProfile -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.17/python-3.11.17-amd64.exe' -OutFile 'python-3.11.17-amd64.exe'"
        start /wait "" python-3.11.17-amd64.exe /quiet InstallAllUsers=1 PrependPath=1 Include_test=0
    )

    py -3.11 --version >nul 2>&1
    if %ERRORLEVEL% equ 0 (
        set "PY_CMD=py -3.11"
        for /f "delims=" %%A in ('py -3.11 -c "import sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor))"') do set "PYVER=%%A"
    ) else (
        py -3.12 --version >nul 2>&1
        if %ERRORLEVEL% equ 0 (
            set "PY_CMD=py -3.12"
            for /f "delims=" %%A in ('py -3.12 -c "import sys; print(str(sys.version_info.major) + '.' + str(sys.version_info.minor))"') do set "PYVER=%%A"
        ) else (
            echo ❌ Failed to install Python 3.11 or 3.12 automatically. Please install it manually.
            exit /b 1
        )
    )
)

echo Python interpreter selected: %PY_CMD% (%PYVER%)

:: Create virtual environment if missing
if not exist venv (
    %PY_CMD% -m venv venv
    echo ✅ Virtual environment created.
)

:: Activate the virtual environment
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate.bat
) else (
    echo ❌ Cannot find venv\Scripts\activate.bat. Please run this script from the repository root.
    exit /b 1
)

set "VENV_PYTHON=venv\Scripts\python.exe"

echo 📥 Installing dependencies...
%VENV_PYTHON% -m pip install --upgrade pip

echo ⚠️ Detected Windows environment. Installing CPU-only PyTorch and remaining Python packages.
echo If PyTorch import fails later, install the Visual C++ Redistributable from:
echo https://aka.ms/vs/17/release/vc_redist.x64.exe
%VENV_PYTHON% -m pip install --index-url https://download.pytorch.org/whl/cpu torch
%VENV_PYTHON% -m pip install numpy fastapi uvicorn pydantic

echo 🔍 Verifying PyTorch import...
%VENV_PYTHON% -c "import torch; print('✅ torch imported successfully: ' + torch.__version__)"
if %ERRORLEVEL% neq 0 (
    echo ❌ PyTorch did not import successfully. Attempting to install Visual C++ Redistributable.
    set "VC_REDIS_URL=https://aka.ms/vs/17/release/vc_redist.x64.exe"
    set "VC_REDIS_FILE=vc_redist.x64.exe"
    powershell -NoProfile -Command "Invoke-WebRequest -Uri '%VC_REDIS_URL%' -OutFile '%VC_REDIS_FILE%'"
    if exist "%VC_REDIS_FILE%" (
        echo Installing Visual C++ Redistributable silently...
        "%VC_REDIS_FILE%" /install /quiet /norestart
        echo Waiting for install to complete...
        timeout /t 10 /nobreak >nul
        echo Reinstalling torch in the virtual environment...
        %VENV_PYTHON% -m pip install --force-reinstall --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
        %VENV_PYTHON% -c "import torch; print('✅ torch imported successfully after redistributable install: ' + torch.__version__)"
        if %ERRORLEVEL% neq 0 (
            echo ❌ PyTorch still fails to import after installing the VC runtime.
            echo Please run the installer manually or install it from:
            echo %VC_REDIS_URL%
            exit /b 1
        )
    ) else (
        echo ❌ Failed to download the Visual C++ Redistributable.
        exit /b 1
    )
)

echo 🏋️ Running federated training simulation...
%VENV_PYTHON% src\train_federated.py
if %ERRORLEVEL% neq 0 (
    echo ❌ Federated training failed. Fix the preceding error before starting the server.
    exit /b 1
)

echo 🚀 Starting FastAPI Cloud serving gateway...
%VENV_PYTHON% -m uvicorn src.server:app --host 0.0.0.0 --port 8000
ENDLOCAL
