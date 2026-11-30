#!/usr/bin/env bash
# Writes a Hugging Face Static Space folder for the camera app: the built apps site and a README.md whose front matter
# sets the Space up, with the COOP and COEP headers that make the page cross-origin isolated (multi-threaded WASM).
# GitHub Pages cannot send them. Build the site first, with the camera app only (the speech app's voice is
# non-commercial and must not be published):
#   VOICI_APPS=camera-objects LITE_SITES=voici bash scripts/lite-build.sh
#   bash scripts/make-space.sh build/space
# Then upload the folder to a Space of type "static" (see docs/DEVELOPMENT.md).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SITE="$ROOT_DIR/workspace/public/apps"
OUT="${1:?usage: make-space.sh OUT_DIR}"

if [ ! -f "$SITE/voici/render/camera-objects.html" ]; then
  echo "No built apps site: run VOICI_APPS=camera-objects LITE_SITES=voici bash scripts/lite-build.sh" >&2
  exit 1
fi
if [ -e "$SITE/voici/render/speak-french.html" ]; then
  echo "The site has the speech app (a non-commercial voice): rebuild it with VOICI_APPS=camera-objects" >&2
  exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT"
cp -R "$SITE/." "$OUT/"
cat > "$OUT/README.md" <<'EOF'
---
title: lmLite camera objects
emoji: 📷
colorFrom: blue
colorTo: indigo
sdk: static
app_file: camera-objects.html
pinned: false
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Take a photo with the camera and an object-detection model (DETR-ResNet-50) names what is in it. The model runs in
your browser: the photo never leaves the page. Built with [lmLite](https://github.com/decitre/lmlite), browser machine
learning from Python.

This copy is served with the COOP and COEP headers, so that WebAssembly can use several threads.
EOF
# A Static Space serves relative to the directory of app_file, so the entry file is at the top of the folder and takes
# the visitor to the app (a nested app_file made every other file a 404).
cat > "$OUT/camera-objects.html" <<'EOF'
<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=voici/render/camera-objects.html">
<title>lmLite camera objects</title>
<a href="voici/render/camera-objects.html">Open the camera app</a>
EOF
echo "Space folder written to $OUT"
