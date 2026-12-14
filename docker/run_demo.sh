#!/usr/bin/env bash
# Headless L2E calibration demo; see docker/demo.py for the steps and environment variables.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
exec python3 docker/demo.py "$@"
