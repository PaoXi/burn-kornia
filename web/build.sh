#!/usr/bin/env bash
# Build the browser demo into web/dist. See README.md.
set -euo pipefail
cd "$(dirname "$0")"

cargo build --release --target wasm32-unknown-unknown
rm -rf dist
wasm-bindgen --target web --no-typescript --remove-name-section --out-dir dist/pkg \
    "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/burn_kornia_web.wasm"
cp ./*.html ./*.css ./*.js ../assets/{card.png,straighten.gif,depth_from_photos.gif} dist/
du -h dist/pkg/*.wasm
