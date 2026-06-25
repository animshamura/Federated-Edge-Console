@echo off
REM Run Python unittest suites for the privacy-preserving ML system
set "PY_CMD=python"
where py >nul 2>&1
if %ERRORLEVEL% equ 0 (
    py -3.11 --version >nul 2>&1 && set "PY_CMD=py -3.11" || (
        py -3.12 --version >nul 2>&1 && set "PY_CMD=py -3.12"
    )
)
%PY_CMD% -m unittest discover -s tests -p "test_*.py"
