# Runtime scope and positioning

lmLite is a lightweight orchestration layer for browser-local language-model
inference from Python. JupyterLite, with Xeus-Python or Pyodide, is its primary
integration. The package provides async generation, embeddings, classification,
and in-memory cosine similarity search, Transformers.js task pipelines (text,
vision, speech and image-output tasks), bare ONNX models through `OnnxModel`,
and a microphone widget, together with browser model caching, hosted assets,
and portable model ZIP import/export.

## What lmLite adds

Transformers.js and ONNX Runtime load and execute the models. lmLite bridges
those capabilities into browser Python and handles notebook-oriented loading
progress, model-source discovery, and independent embedding device/dtype
configuration. Models and browser/runtime capabilities determine inference
quality, compatibility, and resource requirements.

This makes lmLite useful for teaching, interactive experimentation, and small
browser-local prototypes without a remote inference service. Model and runtime
downloads may still require network access; local inference does not mean a
fresh installation works offline.

lmLite is not a model-training toolkit, a production inference service, a
vector database, or a complete RAG framework. Its similarity helper embeds
documents and ranks them by cosine similarity in memory. Applications remain
responsible for chunking, model-specific input preparation, persistent indexes,
retrieval policy, prompt construction, and evaluation.

## Inference outside JupyterLite

### Standalone Pyodide browser applications

JupyterLite's notebook interface is not inherently required for browser
inference. A standalone Pyodide application is a potential integration target,
but there is no turnkey standalone integration documented or guaranteed here.
The host would need to provide the Python-to-JavaScript bridge, load the package
and Transformers.js dependencies, and integrate asynchronous initialization
and progress display.

Notebook widget progress is tied to notebook frontend support. A custom host
would need to accommodate that behavior or provide suitable progress rendering.
It must also account for browser memory, model/backend/dtype compatibility,
and HTTP(S) access and CORS for model files.

Automatic hosted-model discovery recognizes JupyterLite URLs. A host without
those URLs should provide `hosted_models_url` pointing to an HTTP(S) model
directory with `manifest.json` and the expected namespace/model layout.
Model preparation is described in [the model guide](MODELS.md).

### JavaScript browser applications

**JavaScript runtime:** `lmlite.js` exposes `BrowserRuntime` and helper functions
under a single `globalThis.lmLite` namespace for integration with the Python API. These interfaces are
internal implementation details, not a separately documented or versioned
JavaScript SDK. Direct JavaScript usage may be possible, but its initialization,
integration, and compatibility are not guaranteed independently of the Python API.

For an application already written in JavaScript, direct Transformers.js is
usually the simpler choice unless lmLite's model-loading and cache workflows
provide a specific benefit.

## Native Python and Node.js

The Python API calls a browser `js` bridge. A conventional CPython process or
server-backed Jupyter kernel does not supply that bridge. There, `pip install
'lmlite[native]'` adds a headless onnxruntime backend that runs the same ONNX
files for `Embedder`, `Classifier`, greedy `LLM.generate()`, `OnnxModel` and
`tokenizer()` (see [the native guide](guides/native-backend.md)); the other
calls, such as `pipeline()`, raise an error that says they need a browser
kernel. The native backend is for tuning models before shipping them, not an
inference service.

Node.js is also not supported for inference as-is: the runtime uses
browser-oriented dependency loading and APIs such as the browser Cache API.
Using Node.js for development tests is separate from supporting it as an
application inference runtime.

## Desktop and CI model preparation

Model preparation does work outside the browser. The `lmlite-models` CLI and
`host_models` / `pack_models` helpers in `lmlite.model_assets` prepare downloaded
assets for static hosting or ZIP portability without performing inference.
They can be used from desktop Python or CI independently of JupyterLite.

## Choosing a kernel: xeus-python or Pyodide

lmLite runs the same Python API on both, and both are covered by the browser tests (see [DEVELOPMENT.md](DEVELOPMENT.md)). The model code is the same JavaScript (`lmlite.js`, Transformers.js, ONNX Runtime Web) in both, so inference speed does not depend on the kernel.

| | xeus-python | Pyodide |
|:--|:--|:--|
| What it is | CPython built with emscripten, packages from the emscripten-forge conda channel, bridged with `pyjs` | CPython built with emscripten, wheels from the Pyodide distribution and PyPI, bridged with `pyodide.ffi` |
| Cross-origin isolation (multi-threaded WASM) | works with pyjs 4.1.0 or later (jl-forge 0.6.0 and later); 137 ms to 50 ms on a long input | works; the same 2.5 to 3.5 times speedup (see [NATIVE.md](NATIVE.md)) |
| Python call overhead | about 0.05 ms per `encode()` | about 0.02 ms per `encode()` |
| Differences lmLite works around | a function passed to JavaScript is an object, not a callable; binary widget traits set by the browser never reach the kernel (the microphone recording travels as base64); loading a FreeType font hangs (use `ImageFont.load_default_imagefont()`) | none found so far |
| Site build | `jl-forge` solves a conda environment on the first build | `jl-forge` with `uv` and the wheels in `pyproject.toml`; the site fetches nothing from PyPI |

Both kernels need the same things from the host: the page's service worker proxies cross-origin requests, so headers for isolation have to come from the server (GitHub Pages cannot send them).

**Recommendation.** Use xeus-python by default: it is the kernel of the hosted demos and of most tests (the real JupyterLab UI test, `lab-smoke`, runs on it). Use Pyodide when you want the smallest differences from desktop Python: an install of any pure-Python wheel from PyPI at run time, no workarounds in widget or font code, and a site build without a conda solve. The workarounds above are in lmLite and the notebooks, so a notebook of this project runs on either.

Not measured: kernel start-up time, the size of each site, and memory use of the kernel itself. Measure those with your own notebooks before choosing on size or start-up.

## Browsers tested

- **Chromium and Firefox:** the notebooks for images, speech and the microphone run in the real JupyterLab UI with xeus-python (`lab-smoke`, with Playwright's browsers; see [DEVELOPMENT.md](DEVELOPMENT.md)). A user report adds stock Firefox 159 on an Apple-silicon Mac: model downloads, text to speech and the text-to-image recipe on WebGPU worked.
- **Safari:** Playwright's WebKit is tested for cross-origin isolation (see [NATIVE.md](NATIVE.md)); the notebooks have not been run in Safari on a Mac. On an iPad it was run by hand, see the next section.
- **WebGPU:** needs a hardware adapter. Headless Chromium uses a software adapter without float16 shaders, which is enough for small models but not for the text-to-image recipe.

### Observed on real devices

One owner's hand runs of the demos and the two apps, mostly single runs and not a test matrix. Times are for one photo or one generation. The apps' Debug box prints the browser, the WebGPU adapter and the backend that ran. The linked issues have the details.

**iPad (A16), Safari.** Apple adapter, `shader-f16`, 44 storage buffers.
- A shared WebAssembly memory of 1 GB was accepted and 2 GB refused, so onnxruntime-web failed to start for any model until #127 and #128. Now the camera app runs on WebGPU (DETR, 10.5 s per photo) and DistilGPT-2 loads.
- Model files of about 300 MB fail with `std::bad_alloc`; see [MODELS.md](MODELS.md#limited-memory-an-ipad-running-safari) (#45).
- On the Hugging Face Space, WebGPU works in every browser tried: 2.9 to 4.1 s per photo (Safari 3.1 s), one to three photos each.

**Galaxy S20 FE, Chrome 158.** Qualcomm adapter (Adreno 6xx), `shader-f16`, 16 storage buffers.
- WebGPU runs **without an error and returns nothing** (DETR: no candidate above 0.05, after 28.6 s). The library retries on WASM (#153). The first photo of a page load took 22.8 s and the next two 8.9 s and 8.7 s, so the failed attempt costs about 14 s, once.
- WASM can legitimately return few candidates (1 to 3 above 0.05), so an empty list is not always a failure; the retry then costs one extra WASM run.
- DETR on WASM takes about 25.7 s per photo at the default size and 8.9 s with `image_size=480` (#133).
- On the Space (cross-origin isolated) the same app took 2.84 s per photo, against 8.95 s on GitHub Pages: 3.15 times faster (#86).
- Generation (`LLM`, #114), SmolLM2-135M, 16 tokens: WebGPU `q4` took 2.4 to 3.1 s and WASM `q8` 1.4 to 2.0 s. The Mac takes 0.20 s and 0.98 s. WebGPU text differs from the Mac's; WASM text is identical on both. **SmolLM2-360M `q4` on WebGPU crashed the tab, twice** (#161).

**Galaxy S20 FE, Firefox 160.** No WebGPU (`navigator.gpu` is absent), so the apps load on WASM straight away. DETR with `image_size=480` took 9.4 s, as in Chrome on WASM. SmolLM2-360M `q8` on WASM took 3.8 to 4.1 s per 16-token prompt.

**Galaxy Tab S10 Lite.** The camera app and the translator worked in Chrome and Firefox; the backend was not shown. On the Space there is no adapter, and WASM took about 2 s per photo.

**Mac (Apple silicon), Firefox 161.** An adapter with only 9 storage buffers, which is also why 4-bit models fail on Firefox's WebGPU (see [MODELS.md](MODELS.md#generation-dtype-selection)). DETR failed at its first run (`Failed to create a WebGPU compute pipeline ... set_output_by_indices`), and the retry on WASM failed too until onnxruntime-web was started afresh (#122). Now it swaps to WASM and detects in 5.7 s.

**Mac, Chrome and Safari.** The camera app runs on the deployed site. DETR on WASM, single-threaded, takes 5.0 to 5.6 s per 640 x 480 photo.

What this means in practice:
- **Do not assume a WebGPU adapter works.** It can return nothing (S20 FE) or fail at the first inference (Mac, Firefox). When a run raises or returns nothing, the library retries once on WASM (#152 to #159). It does not cover a slow run or a crashed tab.
- **WebGPU is not always faster.** On the S20 FE, `q4` on WebGPU was slower than `q8` on WASM with a 135M model and crashed with a 360M one, while the Mac was 5 times faster. So `LLM` defaults to WASM, and WebGPU is an opt-in (#114): use `dtype="q4"` with it, since `q4` is slow on WASM.
- **Check which backend ran** with `llm.backend` or the Debug box, and use `backend_fallback=False` to prove inference ran on the GPU.
- **A phone on WASM is slow for large inputs:** about 9 s per DETR photo at `image_size=480` (#126, #133).
