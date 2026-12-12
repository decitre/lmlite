# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Opt-in browser check that the onnxruntime-web files a site serves start where a shared WebAssembly memory is limited
to 1 GB.

Some browsers refuse a shared memory with a large maximum: an iPad running Safari threw `RangeError: Out of memory` for
2 GB and 4 GB and accepted 1 GB (#45; the limit differs between devices, Safari versions and even reloads). onnxruntime-web
asks for 4 GB, so it could not start there whatever the model. `scripts/lite-build.sh` patches the glue to try 4, 2, 1 GB
and 512 MB. The test makes Chromium refuse above 1 GB and instantiates both wasm modules from the built site:
`LITE_SITES=voici bash scripts/lite-build.sh`, then `pixi run wasm-memory-smoke`.
"""

import functools
import http.server
import threading
from pathlib import Path

import pytest
from kernels import run_in_pyodide
from playwright.sync_api import sync_playwright

pytestmark = pytest.mark.browser

PUBLIC = Path(__file__).resolve().parents[2] / "workspace/public"
VENDOR = "apps/vendor/transformers/"
LIMIT = """(() => {
  const Original = WebAssembly.Memory;
  WebAssembly.Memory = function (descriptor) {
    if (descriptor.shared && descriptor.maximum > 16384) throw new RangeError('Out of memory');  // 1 GB, as on an iPad
    return new Original(descriptor);
  };
  WebAssembly.Memory.prototype = Original.prototype;
})()"""
INSTANTIATE = """async (base) => {
  const out = {};
  for (const file of ['ort-wasm-simd-threaded.asyncify.mjs', 'ort-wasm-simd-threaded.mjs']) {
    try {
      const factory = (await import(base + file)).default;
      const module = await factory({ locateFile: (name) => base + name });
      out[file] = module.HEAPU8.length >= 256 * 65536 ? 'ok' : 'small';
    } catch (error) {
      out[file] = 'ERR ' + String(error?.message ?? error).slice(0, 100);
    }
  }
  return out;
}"""


def test_onnxruntime_instantiates_when_a_shared_memory_is_limited_to_1_gb():
    if not (PUBLIC / VENDOR / "ort-wasm-simd-threaded.mjs").is_file():
        pytest.skip("no built site in workspace/public: run `LITE_SITES=voici bash scripts/lite-build.sh`")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(PUBLIC)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page()
            page.add_init_script(LIMIT)
            page.goto(f"{base}/{VENDOR}")  # a directory listing: a page with an origin and no script
            result = page.evaluate(INSTANTIATE, f"{base}/{VENDOR}")
            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    assert result == {"ort-wasm-simd-threaded.asyncify.mjs": "ok", "ort-wasm-simd-threaded.mjs": "ok"}


# DistilGPT-2 q8 (85 MB) needs a heap between 768 MB and 1 GB to create its session with weight packing off, and more than
# 1 GB with it on: with a 1 GB heap it failed with std::bad_alloc, as on an iPad (#45). The script makes the page behave
# like that Safari: a shared memory above 1 GB is refused when lmlite.js checks for it (initial: 1 page), and
# onnxruntime-web gets the 1 GB that the patched glue would settle for (it asks for initial: 256 pages).
HEAP_1GB = """(() => {
  const Original = WebAssembly.Memory;
  WebAssembly.Memory = function (descriptor) {
    if (!descriptor.shared) return new Original(descriptor);
    if (descriptor.initial === 1 && descriptor.maximum > 16384) throw new RangeError('Out of memory');
    return new Original({ ...descriptor, maximum: Math.min(descriptor.maximum, 16384) });
  };
  WebAssembly.Memory.prototype = Original.prototype;
})()"""
KERNEL_DISTILGPT2 = """
import json
from lmlite import TextGenerator

llm = await TextGenerator.create(generator_model="distilgpt2", backend="wasm", dtype="q8", quiet=True, max_new_tokens=8, do_sample=False)
text = await llm.generate("Python is")
await llm.dispose()
print("RESULT" + json.dumps({"generated": bool(text)}))
"""


def test_distilgpt2_loads_when_the_heap_is_limited_to_1_gb(source_server):
    result = run_in_pyodide(source_server, KERNEL_DISTILGPT2, init_script=HEAP_1GB)  # a download of 85 MB, once
    assert result == {"generated": True}
