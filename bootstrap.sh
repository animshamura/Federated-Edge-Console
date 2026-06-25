#!/bin/bash
set -e

echo "================================================================="
echo "🚀 Initializing Broad Federated ML Infrastructure Pipeline"
echo "================================================================="

PYTHON_CMD=""
PYTHON_CMD_ARGS=""

if command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD=python3
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD=python
elif command -v py >/dev/null 2>&1; then
    PYTHON_CMD=py
else
    echo "❌ Python is not installed or not available in PATH."
    exit 1
fi

if [[ "$OSTYPE" == msys* ]] || [[ "$OSTYPE" == cygwin* ]] || [[ "$OSTYPE" == win32* ]]; then
    if command -v py >/dev/null 2>&1; then
        if py -3.11 --version >/dev/null 2>&1; then
            PYTHON_CMD=py
            PYTHON_CMD_ARGS="-3.11"
        elif py -3.12 --version >/dev/null 2>&1; then
            PYTHON_CMD=py
            PYTHON_CMD_ARGS="-3.12"
        fi
    fi

    if ! $PYTHON_CMD $PYTHON_CMD_ARGS -c 'import sys; sys.exit(0)' >/dev/null 2>&1; then
        echo "⚠️ Python 3.11/3.12 is not installed. Attempting automatic installation..."
        if command -v winget >/dev/null 2>&1; then
            echo "winget found. Installing Python 3.11..."
            winget install --id Python.Python.3.11 -e --accept-package-agreements --accept-source-agreements || true
        fi

        if ! py -3.11 --version >/dev/null 2>&1; then
            echo "Downloading Python 3.11 installer..."
            if command -v curl >/dev/null 2>&1; then
                curl -L -o python-3.11.17-amd64.exe https://www.python.org/ftp/python/3.11.17/python-3.11.17-amd64.exe
            else
                powershell.exe -NoProfile -Command "Invoke-WebRequest -Uri 'https://www.python.org/ftp/python/3.11.17/python-3.11.17-amd64.exe' -OutFile 'python-3.11.17-amd64.exe'"
            fi
            powershell.exe -NoProfile -Command "Start-Process .\\python-3.11.17-amd64.exe -ArgumentList '/quiet InstallAllUsers=1 PrependPath=1 Include_test=0' -Wait"
        fi

        if py -3.11 --version >/dev/null 2>&1; then
            PYTHON_CMD=py
            PYTHON_CMD_ARGS="-3.11"
        elif py -3.12 --version >/dev/null 2>&1; then
            PYTHON_CMD=py
            PYTHON_CMD_ARGS="-3.12"
        else
            echo "❌ Failed to install Python 3.11 or 3.12 automatically. Please install it manually."
            exit 1
        fi
    fi
fi

PYTHON_VERSION=$($PYTHON_CMD $PYTHON_CMD_ARGS -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Python interpreter detected: ${PYTHON_VERSION}"

if [[ "$OSTYPE" == msys* ]] || [[ "$OSTYPE" == cygwin* ]] || [[ "$OSTYPE" == win32* ]]; then
    if [[ "$PYTHON_VERSION" != "3.11" && "$PYTHON_VERSION" != "3.12" ]]; then
        echo "❌ Unsupported Python version for PyTorch on Windows: ${PYTHON_VERSION}"
        exit 1
    fi
fi

if [ ! -d "venv" ]; then
    $PYTHON_CMD $PYTHON_CMD_ARGS -m venv venv
    echo "✅ Virtual environment created."
fi

VENV_PYTHON="venv/bin/python"
if [ -f "venv/Scripts/python.exe" ]; then
    VENV_PYTHON="venv/Scripts/python.exe"
fi

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
elif [ -f "venv/Scripts/activate" ]; then
    source venv/Scripts/activate
fi

echo "📥 Installing dependencies..."
$VENV_PYTHON -m pip install --upgrade pip

if [[ "$OSTYPE" == msys* ]] || [[ "$OSTYPE" == cygwin* ]] || [[ "$OSTYPE" == win32* ]]; then
    echo "⚠️ Detected Windows environment. Installing CPU-only PyTorch and remaining Python packages."
    echo "If PyTorch import fails later, install the Visual C++ Redistributable from:"
    echo "https://aka.ms/vs/17/release/vc_redist.x64.exe"
    $VENV_PYTHON -m pip install --index-url https://download.pytorch.org/whl/cpu torch
    $VENV_PYTHON -m pip install numpy fastapi uvicorn pydantic
else
    $VENV_PYTHON -m pip install torch numpy fastapi uvicorn pydantic
fi

echo "🔍 Verifying PyTorch import..."
if ! $VENV_PYTHON -c "import torch; print('✅ torch imported successfully: ' + torch.__version__)" >/dev/null 2>&1; then
    echo "❌ PyTorch did not import successfully. Attempting to install Visual C++ Redistributable."
    VC_REDIS_URL="https://aka.ms/vs/17/release/vc_redist.x64.exe"
    VC_REDIS_FILE="vc_redist.x64.exe"
    if command -v curl >/dev/null 2>&1; then
        curl -L -o "$VC_REDIS_FILE" "$VC_REDIS_URL"
    else
        powershell.exe -NoProfile -Command "Invoke-WebRequest -Uri '$VC_REDIS_URL' -OutFile '$VC_REDIS_FILE'"
    fi
    if [ -f "$VC_REDIS_FILE" ]; then
        powershell.exe -NoProfile -Command "Start-Process .\\$VC_REDIS_FILE -ArgumentList '/install','/quiet','/norestart' -Wait"
        echo "🔁 Reinstalling torch in the virtual environment after VC runtime installation..."
        $VENV_PYTHON -m pip install --force-reinstall --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
        if ! $VENV_PYTHON -c "import torch; print('✅ torch imported successfully after redistributable install: ' + torch.__version__)" >/dev/null 2>&1; then
            echo "❌ PyTorch still fails to import after installing the VC runtime."
            echo "Please run the installer manually or install it from:"
            echo "$VC_REDIS_URL"
            exit 1
        fi
    else
        echo "❌ Failed to download the Visual C++ Redistributable."
        exit 1
    fi
fi

echo "🏋️ Running federated training simulation..."
$VENV_PYTHON src/train_federated.py

echo "🚀 Starting FastAPI Cloud serving gateway..."
echo "================================================================="
$VENV_PYTHON -m uvicorn src.server:app --host 0.0.0.0 --port 8000
