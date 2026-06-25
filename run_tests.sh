#!/bin/bash
set -e

echo "================================================================="
echo "🧪 Running Python unittest suite for the privacy-preserving ML system"
echo "================================================================="

if [ -n "$VIRTUAL_ENV" ]; then
  python -m unittest discover -s tests -p "test_*.py"
elif command -v python3 >/dev/null 2>&1; then
  python3 -m unittest discover -s tests -p "test_*.py"
elif command -v python >/dev/null 2>&1; then
  python -m unittest discover -s tests -p "test_*.py"
else
  echo "❌ Python is not installed or not available in PATH."
  exit 1
fi

echo "✅ Tests completed."
