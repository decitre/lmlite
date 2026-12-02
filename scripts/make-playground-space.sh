#!/usr/bin/env bash
# Writes a Hugging Face Static Space folder for the playground: the built xeus-python and Pyodide JupyterLite sites, with
# their notebooks, an entry page that opens ch01_demo.ipynb, and a README.md whose front matter sets the Space up with the
# COOP, COEP and CORP headers that make the page cross-origin isolated (multi-threaded WASM). GitHub Pages cannot send
# them. Build the two sites first, without bundled models:
#   LITE_SITES="xeus pyodide" bash scripts/lite-build.sh
#   bash scripts/make-playground-space.sh build/playground
# Then upload the folder to a Space of type "static" (see docs/DEVELOPMENT.md).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PUBLIC="$ROOT_DIR/workspace/public"
OUT="${1:?usage: make-playground-space.sh OUT_DIR}"

for site in xeus pyodide; do
  if [ ! -f "$PUBLIC/$site/lab/index.html" ]; then
    echo "No built $site site: run LITE_SITES=\"xeus pyodide\" bash scripts/lite-build.sh" >&2
    exit 1
  fi
  if [ -e "$PUBLIC/$site/files/models" ]; then
    echo "The $site site has bundled models (BUNDLE_MODELS): several tested models are non-commercial, rebuild without" >&2
    exit 1
  fi
done

rm -rf "$OUT"
mkdir -p "$OUT"
cp -R "$PUBLIC/xeus" "$OUT/xeus"
cp -R "$PUBLIC/pyodide" "$OUT/pyodide"
cat > "$OUT/README.md" <<'EOF'
---
title: lmLite playground
emoji: 🧪
colorFrom: blue
colorTo: indigo
sdk: static
app_file: index.html
pinned: false
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

The [lmLite](https://github.com/decitre/lmlite) notebooks in JupyterLite: language models, embeddings, vision, speech
and ONNX models, run from Python in your browser. Nothing is sent to a server. The models are downloaded from the
Hugging Face Hub by your browser the first time a notebook needs them (tens to hundreds of MB), and some of the
tested models have non-commercial licences (see the models page of the lmLite docs).

This copy is served with the COOP and COEP headers, so that WebAssembly can use several threads.
EOF
# A Static Space serves relative to the directory of app_file, so the entry file is at the top of the folder.
cat > "$OUT/index.html" <<'EOF'
<!doctype html>
<meta charset="utf-8">
<meta http-equiv="refresh" content="0; url=xeus/lab/index.html?path=ch01_demo.ipynb">
<title>lmLite playground</title>
<p><a href="xeus/lab/index.html?path=ch01_demo.ipynb">Open the lmLite playground</a> (xeus-python kernel).</p>
<p><a href="pyodide/lab/index.html?path=ch01_demo.ipynb">The same notebook with the Pyodide kernel.</a></p>
EOF
# The project revision the folder was built from, so that a Space can be updated from, and traced to, a known commit.
{
  git -C "$ROOT_DIR" rev-parse HEAD
  [ -z "$(git -C "$ROOT_DIR" status --porcelain --untracked-files=no)" ] || echo "(with uncommitted changes)"
} > "$OUT/REVISION"
echo "Space folder written to $OUT (revision $(head -1 "$OUT/REVISION" | cut -c1-7))"
