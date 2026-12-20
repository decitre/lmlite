# Runtime scope and positioning

lmLite is a thin layer for browser-local model inference from Python, mainly in JupyterLite with xeus-python or Pyodide. It covers generation, embeddings, classification, Transformers.js task pipelines, bare ONNX models (`OnnxModel`), the microphone and camera widgets, model caching, hosted assets and model ZIP import and export.

## What lmLite adds

Transformers.js and ONNX Runtime run the models. lmLite bridges them into browser Python and adds notebook loading progress, model-source discovery and a separate device and dtype for embeddings. Quality, compatibility and memory needs come from the models and the browser.

It suits teaching, experiments and small prototypes with no inference server. Downloads still need the network, so a fresh install does not work offline.

It is not a training toolkit, a production inference service, a vector database or a RAG framework. The similarity helper ranks documents by cosine similarity in memory; chunking, persistent indexes, retrieval and evaluation are up to the application.

## Inference outside JupyterLite

**A standalone Pyodide page** is possible but not documented or guaranteed. The host must provide the Python-to-JavaScript bridge, load the package and Transformers.js, show progress, and handle browser memory and CORS for model files. Automatic model discovery recognizes JupyterLite URLs only: elsewhere, pass `hosted_models_url` pointing to a directory with `manifest.json` (see [the model guide](MODELS.md)).

**A JavaScript application:** `lmlite.js` exposes `globalThis.lmLite`, but that is internal, not a versioned JavaScript SDK. Direct Transformers.js is usually simpler unless you want lmLite's loading and cache workflows.

## Native Python and Node.js

The Python API needs a browser `js` bridge, which a normal CPython process or server-backed Jupyter kernel lacks. There, `pip install 'lmlite[native]'` adds a headless onnxruntime backend for `Embedder`, `Classifier`, greedy `TextGenerator.generate()`, `OnnxModel` and `tokenizer()` (see [the native guide](guides/native-backend.md)); other calls, such as `pipeline()`, raise an error saying they need a browser kernel. It is for tuning models, not for serving.

Node.js is not supported for inference: the runtime uses browser APIs such as the Cache API. It is fine for development tests.

## Desktop and CI model preparation

The `lmlite-models` CLI and the `host_models` and `pack_models` helpers in `lmlite.model_assets` prepare models for static hosting or ZIP transfer, with no inference. They run from desktop Python or CI, with no JupyterLite.

## Choosing a kernel: xeus-python or Pyodide

Both run the same Python API and are covered by the browser tests (see [DEVELOPMENT.md](DEVELOPMENT.md)). The model code is the same JavaScript, so inference speed does not depend on the kernel.

| | xeus-python | Pyodide |
|:--|:--|:--|
| What it is | CPython on emscripten, conda packages from emscripten-forge, bridged with `pyjs` | CPython on emscripten, wheels from Pyodide and PyPI, bridged with `pyodide.ffi` |
| Cross-origin isolation (threaded WASM) | works with pyjs 4.1.0 or later (jl-forge 0.6.0 and later); 137 ms to 50 ms on a long input | works, with the same 2.5 to 3.5 times speedup (see [cross-origin isolation](explanation/cross-origin-isolation.md)) |
| Python call overhead | about 0.05 ms per `encode()` | about 0.02 ms per `encode()` |
| Workarounds in lmLite | a function passed to JavaScript is an object, not a callable; binary widget traits from the browser never reach the kernel (the recording travels as base64); a FreeType font hangs (use `ImageFont.load_default_imagefont()`) | none found |
| Site build | `jl-forge` solves a conda environment on the first build | `jl-forge` with `uv` and the wheels in `pyproject.toml`; nothing is fetched from PyPI |

Both need the server to send the isolation headers, since the page's service worker proxies cross-origin requests (GitHub Pages cannot send them).

**Recommendation:** use xeus-python by default. It runs the hosted demos and most tests, including the real JupyterLab test (`lab-smoke`). Use Pyodide for the fewest differences from desktop Python: run-time installs of pure-Python wheels, no widget or font workarounds, and no conda solve. A notebook of this project runs on either.

Not measured: kernel start-up time, site size and the kernel's own memory use.

## Browsers tested

- **Chromium and Firefox:** the notebooks for images, speech and the microphone run in the real JupyterLab UI with xeus-python (`lab-smoke`, with Playwright's browsers; see [DEVELOPMENT.md](DEVELOPMENT.md)). A user report adds stock Firefox 159 on an Apple-silicon Mac: model downloads, text to speech and the text-to-image recipe on WebGPU worked.
- **Safari:** Playwright's WebKit is tested for cross-origin isolation (see [cross-origin isolation](explanation/cross-origin-isolation.md)); `ch14_image-outputs.ipynb` and the camera app were run by hand in Safari 26.6 on a Mac, and the Lab on an iPad, see the next section.
- **WebGPU:** needs a hardware adapter. Headless Chromium uses a software adapter without float16 shaders, which is enough for small models but not for the text-to-image recipe.

### Observed on real devices

One owner's hand runs, mostly single runs and not a test matrix. The issues have the details.

- **iPad (A16), Safari:** WebGPU works (Apple adapter, 44 storage buffers): DETR takes 3 to 4 s per photo on the Space. A 329 MB generation file failed with `std::bad_alloc` ([memory limits](explanation/memory-limits.md), #45); in a later test (iPadOS 27.2.1) a 347 MB ViT `fp32` file loaded and ran. In the Lab, 135M `q4` generation runs on WebGPU (about 2x faster than `q8` on WASM by the third prompt), and DETR at `fp32` takes 2.7 s against 9.7 s at `q8`. The tab restarted once in a page that had already run several models (#173, #192).
- **iPhone 15, Safari (a tester's report):** WebGPU works and the page is isolated with 4 cores: DETR takes 2.9 s per photo on the Space. In a private tab the app restarts after the first photo (#184).
- **Galaxy S20 FE, Chrome 158:** the Qualcomm adapter returns **nothing, without an error**. The library retries on WASM (#153); the first photo of a page load pays about 14 s for that. `q4` on WebGPU was slower than `q8` on WASM with a 135M model and crashed the tab with a 360M one (#114, #161). DETR on WASM takes 8.9 s per photo with `image_size=480`, or 2.84 s on the Space, which is cross-origin isolated (#86, #133).
- **Galaxy S20 FE, Firefox 160:** no WebGPU, so WASM from the start: DETR takes 9.4 s.
- **Galaxy Tab S10 Lite:** no adapter; WASM takes about 2 s per photo on the Space.
- **Mac (Apple silicon), Firefox 161:** an adapter with 9 storage buffers, so 4-bit models fail on WebGPU (see [MODELS.md](MODELS.md#generation-dtype-selection)). DETR failed at its first run, and the app now swaps to WASM (#122). Firefox 162.0.1: DETR still fails at run (a Metal shader error); generation with `q4` and `fp16` fails at load (`Error in input stream`), and with `q8` the load works but the first `generate()` never returns (#246).
- **Mac (M3 Pro), Safari 26.6:** WebGPU runs, but `q4` generation is no faster than `q8` on WASM (prompts 0.99, 0.94, 0.42 s against 0.79, 0.56, 0.48 s). DETR in the camera app takes 0.22 s on WebGPU (#176).
- **Mac, Chrome:** DETR on WASM takes 5.0 to 5.6 s per photo. Generation with `q4` on WebGPU is 5 to 12 times faster than `q8` on WASM.

What this means in practice:
- **An adapter does not mean WebGPU works.** It can return nothing or fail at the first run. The library retries once on WASM (#152 to #159), but not a slow run or a crashed tab.
- **WebGPU is not always faster,** so `TextGenerator` defaults to WASM and WebGPU is an opt-in (#114). Use `dtype="q4"` with it; `q4` is slow on WASM.
- **Check which backend ran** with `llm.backend` or the apps' Debug box, and use `backend_fallback=False` to prove the GPU ran.
