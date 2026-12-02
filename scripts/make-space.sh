#!/usr/bin/env bash
# Writes a Hugging Face Static Space folder for one of the apps: the built apps site and a README.md whose front matter
# sets the Space up, with the COOP, COEP and CORP headers that make the page cross-origin isolated (multi-threaded WASM).
# GitHub Pages cannot send them. Build the site first, with that app only, so that a Space holds one app:
#   VOICI_APPS=camera-objects LITE_SITES=voici bash scripts/lite-build.sh
#   bash scripts/make-space.sh build/space camera-objects
# The apps are camera-objects (the default) and speak-french. Then upload the folder to a Space of type "static" (see
# docs/DEVELOPMENT.md).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SITE="$ROOT_DIR/workspace/public/apps"
OUT="${1:?usage: make-space.sh OUT_DIR [camera-objects|speak-french]}"
APP="${2:-camera-objects}"

case "$APP" in
  camera-objects)
    TITLE="lmLite camera objects"
    EMOJI="📷"
    DESCRIPTION="Take a photo with the camera and an object-detection model (DETR-ResNet-50, Apache-2.0) names what is in it."
    ;;
  speak-french)
    TITLE="lmLite say it in English, hear it in French"
    EMOJI="💬"
    DESCRIPTION="Say a sentence in English: three models transcribe it (Whisper tiny.en), translate it (opus-mt-en-fr) and say the translation in French (MMS-TTS). Licences, as on the Hugging Face Hub: Whisper tiny.en is Apache-2.0; opus-mt-en-fr is Apache-2.0 (its original repository, Helsinki-NLP/opus-mt-en-fr; the Xenova ONNX conversion this app loads declares none of its own); the French voice is Meta's MMS-TTS under CC-BY-NC-4.0 (its original repository, facebook/mms-tts-fra; the Xenova conversion declares none): non-commercial use only, with attribution. Do not use this app for commercial purposes."
    ;;
  *)
    echo "Unknown app '$APP': camera-objects or speak-french" >&2
    exit 1
    ;;
esac

if [ ! -f "$SITE/voici/render/$APP.html" ]; then
  echo "No built apps site with $APP: run VOICI_APPS=$APP LITE_SITES=voici bash scripts/lite-build.sh" >&2
  exit 1
fi
# One app per Space: the other app's page and notebook would be published with it.
for other in "$SITE"/voici/render/*.html; do
  if [ "$(basename "$other" .html)" != "$APP" ]; then
    echo "The site also has $(basename "$other" .html): rebuild it with VOICI_APPS=$APP" >&2
    exit 1
  fi
done

rm -rf "$OUT"
mkdir -p "$OUT"
cp -R "$SITE/." "$OUT/"
cat > "$OUT/README.md" <<EOF
---
title: $TITLE
emoji: $EMOJI
colorFrom: blue
colorTo: indigo
sdk: static
app_file: $APP.html
pinned: false
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

$DESCRIPTION

The models run in your browser and nothing is sent to a server: the models are downloaded from the Hugging Face Hub by
your browser the first time. Built with [lmLite](https://github.com/decitre/lmlite), browser machine learning from
Python.

This copy is served with the COOP and COEP headers, so that WebAssembly can use several threads.
EOF
# A Static Space serves relative to the directory of app_file, so the entry file is at the top of the folder and takes
# the visitor to the app (a nested app_file made every other file a 404).
cat > "$OUT/$APP.html" <<EOF
<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=voici/render/$APP.html">
<title>$TITLE</title>
<a href="voici/render/$APP.html">Open the app</a>
EOF
echo "Space folder written to $OUT ($APP)"
