#!/usr/bin/env bash
# Build NeuroForge into a single self-contained bundle in dist/.
#
#   ./build.sh
#
# Requires: gleam (>= 1.17) on PATH, and node/npm for esbuild.
set -euo pipefail

cd "$(dirname "$0")"

echo "▸ Compiling Gleam → JavaScript"
gleam build --target javascript

echo "▸ Bundling with esbuild"
mkdir -p dist
npx --yes esbuild web/entry.mjs \
  --bundle \
  --format=iife \
  --minify \
  --outfile=dist/app.js

echo "▸ Copying static assets"
cp web/index.html dist/index.html
cp web/styles.css dist/styles.css

echo "✓ Built dist/  —  open dist/index.html (or run ./serve.sh)"
