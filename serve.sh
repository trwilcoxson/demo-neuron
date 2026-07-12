#!/usr/bin/env bash
# Serve the built app locally on http://localhost:8000 (override with $1).
set -euo pipefail
cd "$(dirname "$0")"
[ -f dist/index.html ] || ./build.sh
exec node web/serve.mjs "${1:-8000}"
