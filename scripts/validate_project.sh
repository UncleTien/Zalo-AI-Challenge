#!/bin/sh
set -eu
PYTHONPATH="${PYTHONPATH:-}:train+public_test/public_test:." python3 -m pytest tests/ -v --timeout=60
