# Development Guide

Installation, tests and site builds for lmLite.

## Prerequisites

- [pixi](https://pixi.sh/) (required)
- [micromamba](https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html) (required for JupyterLite builds)

Supported platforms: macOS (Intel and Apple Silicon) and Linux. Not Windows.

## Installation

```shell
git clone https://github.com/decitre/lmlite.git
cd lmlite
pixi install
pixi run tests
```

If `pixi run tests` fails with "Error launching 'pytest': No such file or directory", the `.pixi` cache is corrupted: `rm -rf .pixi && pixi install --all`.

## Development Tasks

### Running Tests

```bash
pixi run tests         # Python
pixi run js-tests      # JavaScript
pixi run js-bundle     # after editing src/lmlite/js/: rebuild the committed src/lmlite/lmlite.js (js-bundle-check verifies it)
pixi run coverage      # Python coverage
pixi run js-coverage   # JavaScript coverage
pixi run lint          # fixes; lint-check only reports
```

### Node.js Version for JavaScript Tests

If `js-tests` fails with `Cannot find module 'node:path'`, Pixi is picking up an old Node.js from your shell (for example one managed by nvm). Pin a modern one and keep the manifest and lockfile changes:

```bash
pixi add --feature dev 'nodejs>=22,<23'
```

### Browser Smoke Tests

These are opt-in and need network access and Chromium (`pixi run install-browser`). None run in `pixi run tests`. Each task below is `pixi run <task>`; the xeus-python variants run with `pixi run -e xeus-site <task>`, which builds a site first.

Set `LMLITE_MODEL_TIMEOUT_MS` to change the inference wait limit (default 900000 ms).

#### Model Loading Smoke Test

`model-smoke` loads `Xenova/gpt2`. To test another model: `LMLITE_TEST_MODEL_ID=Xenova/TinyLlama-1.1B-Chat-v1.0 LMLITE_TEST_BACKEND=wasm pixi run model-smoke`.

#### Embedding Smoke Tests

`embedding-smoke` runs lmLite's real browser runtime on a bundled, randomly initialized 16-dimensional BERT (`tests/fixtures/models/lmlite/tiny-bert/`, 81 KiB, Apache-2.0, hashes in `fixture.json`). It checks that fp32 and q8 return finite unit-length vectors, and that the right ONNX variant and tokenizer files load from the local server, with no other weight download. The vectors are meaningless: do not use the model for anything else. A test-only fetch adapter redirects the Hub metadata probes that Transformers.js makes to the local files.

```bash
pixi run embedding-smoke
pixi run --environment model-fixture generate-embedding-fixture   # regenerate the fixture
```

See the [fixture notes](https://github.com/decitre/lmlite/blob/main/tests/fixtures/models/lmlite/tiny-bert/README.md).

For a real sentence model (384 dimensions, same assertions):

```bash
pixi run hf Xenova/all-MiniLM-L6-v2 -- config.json tokenizer.json tokenizer_config.json onnx/model.onnx onnx/model_quantized.onnx
LMLITE_TEST_EMBEDDING_MODEL=Xenova/all-MiniLM-L6-v2 pixi run embedding-smoke
```

WASM is the default. `LMLITE_TEST_EMBEDDING_BACKEND=webgpu` runs WebGPU, with no skip and no fallback if it fails. The runtime comes from a CDN, so the test is not offline.

#### Native Backend Parity

`native-parity` runs the same inputs through the browser and the native onnxruntime backend. Embeddings must agree within an L2 distance of `1e-4` (fp32), `1e-3` (fp16, skipped without fp16 weights) and `0.1` (q8: see [why quantized results differ](explanation/backends-and-bridge.md#why-quantized-results-differ-between-backends)), a nearest-anchor margin gate must accept and reject the same inputs, and a greedy GPT-2 generation check runs when `models/Xenova/gpt2` exists. To gate a real model at its threshold:

```bash
LMLITE_TEST_EMBEDDING_MODEL=Xenova/all-MiniLM-L6-v2 LMLITE_PARITY_MARGIN=0.05 pixi run native-parity
```

#### Task Pipeline Smoke Tests

**WebGPU in the tests.** Headless Chromium gives WebGPU a software adapter (SwiftShader: no `shader-f16`, 1 GB buffers), so `backend="webgpu"` tests run but not on your GPU, and their float16 cases skip. Set `LMLITE_WEBGPU_ARGS` to select the GPU, for example on macOS `"--enable-unsafe-webgpu --enable-gpu --use-angle=metal --ignore-gpu-blocklist"`.

The tasks, by theme:

**Tasks (`pipeline()`, `Pipeline.map()`)**

- `task-smoke`: each `pipeline()` task (zero-shot classification, translation, speech recognition, four vision tasks) on WASM and WebGPU, with real Hub models. `LMLITE_TEST_TASK_BACKENDS=wasm` restricts backends. Override a model with `LMLITE_TEST_ZERO_SHOT_MODEL`, `..._TRANSLATION_MODEL`, `..._ASR_MODEL`, `..._IMAGE_CLASSIFICATION_MODEL`, `..._ZERO_SHOT_IMAGE_MODEL`, `..._IMAGE_FEATURES_MODEL` or `..._OBJECT_DETECTION_MODEL`. The file takes about 10 minutes of large downloads from the Hub. On some runs 2 to 4 of 20 tests failed with `net::ERR_NETWORK_IO_SUSPENDED` or `ERR_CONNECTION_RESET` ("network error"), with or without `caffeinate` (#230). A failure prints the failed requests.
- `map-smoke`: `Pipeline.map()` batches, progress, `on_error` and cancelling.
- `image-output-smoke`: the four tasks that return images, with the models of `MODELS.md` (override with `LMLITE_TEST_BACKGROUND_REMOVAL_MODEL`, `..._DEPTH_MODEL`, `..._SEGMENTATION_MODEL`, `..._IMAGE_TO_IMAGE_MODEL`).
- `image-size-smoke`: DETR with and without `image_size=480` finds the same objects in under 70% of the time.
- `speech-smoke`: text to speech with `Xenova/mms-tts-eng` (`LMLITE_TEST_SPEECH_MODEL`), including a load from a locally hosted tree with no request to huggingface.co.
- `text-to-image-smoke`: `ch21_text-to-image.ipynb` on a hardware GPU, against the 2.4 GB SD-Turbo files in `LMLITE_SD_TURBO_DIR` (non-commercial); skipped without them.

**Embedder, Classifier and tokenizer**

- `embedder-smoke`: `Embedder`, `Classifier`, and that `TextGenerator.create(embedding_model=...)` is refused.
- `tokenizer-smoke`, `xeus-tokenizer-smoke`: `tokenizer()` against reference ids from the Rust `tokenizers` library on a bundled Unigram tokenizer (`tests/fixtures/models/lmlite/tiny-unigram/`), with no weight or Hub request, and plain Python ints from `encode()`. Regenerate with `pixi run --environment model-fixture generate-tokenizer-fixture`.

**ONNX models**

- `onnx-smoke`, `xeus-onnx-smoke`, `onnx-map-smoke`, `onnx-notebook-smoke`: `OnnxModel` on a 150-byte model (`tests/fixtures/onnx/scale_add.onnx`, regenerated by `scripts/generate_onnx_fixture.py`), on WASM and WebGPU, with `map()`, a hosted ID, the SHA-256 check, the Cache API and float16 (WebGPU needs `shader-f16`); the notebook one runs `ch20_onnx-models.ipynb`.

**Devices (microphone, camera)**

- `audio-smoke`, `audio-classification-smoke`, `camera-smoke`: the recorder, the camera widget and audio classification with Chromium's fake microphone and camera. No real device, tablet or Safari.

**Notebooks and the Lab UI**

- `lab-smoke`: the image, speech, microphone and camera notebooks in the real JupyterLab UI of the xeus-python site (images decoded, players, widgets, no error output), in Chromium and Firefox. Firefox runs with service workers blocked, because with them a kernel's download from huggingface.co never completes in Playwright's build; a stock Firefox was not checked.
- `vision-notebook-smoke`: the object-detection cells of `ch15_vision.ipynb`.

**Backends and memory**

- `backend-fallback-smoke`: `backend="webgpu"` without WebGPU runs on WASM, and `backend_fallback=False` fails. In xeus-python with a WebGPU adapter it also makes WebGPU pipelines fail and checks that a WASM load still runs.
- `wasm-memory-smoke` (needs `LITE_SITES=voici bash scripts/lite-build.sh`): makes Chromium refuse shared WebAssembly memory above 1 GB, as an iPad did in #45, and checks that the patched onnxruntime-web files still start, and that DistilGPT-2 q8 generates in a 1 GB heap (85 MB download). `scripts/lite-build.sh` patches `new WebAssembly.Memory({initial:256,maximum:65536,shared:!0})` to try 4, 2, 1 GB and 512 MB, and stops if that line changes. At 1 GB `lmlite.js` loads with `disable_prepacking`, because with packing on the session fails with `std::bad_alloc`.

The site build also writes `vendor/transformers/version.txt`, a hash of the vendored files. `lmlite.js` loads each file as `...?rev=<hash>`, so a browser that kept an old copy fetches the new one, while an unchanged file stays cached. `voici-smoke` checks that the camera app does so.

### Generation benchmark

`scripts/benchmark_generation.py` streams three short prompts through SmolLM2-360M and TinyLlama-1.1B (WebGPU `q4`, WASM `q8`) and prints a Markdown table of load time, time to first chunk, answer time and characters per second, plus the answers to compare by eye. It is not a test. `pixi run python scripts/benchmark_generation.py --only "360M-Instruct wasm"` runs one row in the bundled Chromium. With `--user-data-dir DIR` it runs every row in the installed Chrome and adds Gemini Nano (`backend="chrome-prompt-api"`): `DIR` must be a dedicated Chrome profile whose built-in model is already downloaded (Chrome asks for a click to start that). The script starts Chrome itself and attaches Playwright, because a Chrome that Playwright launches reports the model as unavailable. `LMLITE_NANO_PROFILE=DIR pixi run -e xeus-site pytest tests/browser/test_prompt_api.py -m browser -k real_gemini` runs `ch06_gemini-nano.ipynb` on the real model in the same profile (quit Chrome first; Chrome and macOS or Linux only).

## The camera app as a Hugging Face Space (pilot, #86)

GitHub Pages cannot send the COOP and COEP headers, so WebAssembly stays single-threaded there. A Hugging Face **Static Space** can send them (`custom_headers` in its `README.md`; only COEP, COOP and CORP are allowed). With them the camera app took about a third of the time per photo (3.15x on a Galaxy S20 FE, about 3x on a Mac: see [RUNTIME.md](RUNTIME.md#observed-on-real-devices)).

A Space holds one app. To make the folder for the camera app, then the speech app:

```
VOICI_APPS=camera-objects LITE_SITES=voici bash scripts/lite-build.sh
bash scripts/make-space.sh build/space camera-objects

VOICI_APPS=speak-french LITE_SITES=voici bash scripts/lite-build.sh
bash scripts/make-space.sh build/space-speak-french speak-french
```

The folder is the apps site (about 170 MB), a small entry page at the top, and a `README.md` with `sdk: static`, `app_file`, and three headers: COEP, COOP and `cross-origin-resource-policy: cross-origin`. The last is needed because the Space page is itself isolated and shows a blank frame for a document without it. The entry file must be at the top, because a Static Space serves relative to the directory of `app_file`. Create a Static Space, upload with `hf upload <user>/<space> build/space . --repo-type space`, and open the **direct URL** (`https://<user>-<space>.static.hf.space/`), not the Space page, which embeds it in a frame. To check, take a photo with Debug ticked and read `self.crossOriginIsolated` in the console.

`pixi run space-smoke` (after a build with one app; the other app's tests skip) serves the folder with the headers its `README.md` names and checks that the page is isolated and the app does its job (the camera app finds the objects; the speech app transcribes, translates and plays the French voice). The Spaces are `decitre/lmlite-camera-objects` and `decitre/lmlite-speak-french`. Not checked: a stock Firefox or Safari, the camera inside the embedded frame, a real microphone. Playwright's Firefox does not get past "Starting up kernel" on the Space (the service-worker problem above).

The French voice is Meta's MMS-TTS (CC-BY-NC-4.0), so the speech Space README says it is for non-commercial use, with attribution; the models are not bundled. Whisper tiny.en and `opus-mt-en-fr` are Apache-2.0.

## The playground as a Hugging Face Space (#87)

The same, for the JupyterLite playground: the xeus-python and Pyodide Lab sites with their notebooks. The entry page opens `ch01_demo.ipynb` with xeus-python, with a link to Pyodide.

```
LITE_SITES="xeus pyodide" bash scripts/lite-build.sh
bash scripts/make-playground-space.sh build/playground
hf upload <user>/<space> build/playground . --repo-type space --commit-message "lmLite <short revision>"
```

- **No bundled models.** Build without `BUNDLE_MODELS`: several tested models are non-commercial (see [MODELS.md](MODELS.md)), and the script refuses a site that has them. Notebooks download from the Hub in the visitor's browser.
- **Size:** about 215 MB in 1800 files.
- **Updating:** the script writes `REVISION` (the commit, and a line if the tree was dirty). Check out the commit, rebuild, make the folder, upload; only changed files are sent.

`pixi run playground-smoke` (after the two builds) runs `ch08_tokenizers.ipynb` in the real JupyterLab UI for each kernel, on the isolated page. The Space is `decitre/lmlite-playground` (direct URL https://decitre-lmlite-playground.static.hf.space/). Tested in headless Chromium: xeus-python runs the notebook in 23 s, also in the Space page's frame. Pyodide runs it too, but only after about 75 s: the kernel reports idle at once, and a Run All pressed then ran nothing, with no error. Start with xeus-python, as [RUNTIME.md](RUNTIME.md) recommends. Not covered: other browsers, phones, a notebook that loads a language model.

### Building a Wheel

```bash
pixi run wheel
```

### Version Management

Set the version in README.md and `src/lmlite/version.py`, with no commit or tag:

```bash
pixi run set-version <M>.<m>.<p>
```

## Building JupyterLite Demo

```bash
pixi run jupyterlite
```

Follow the instructions it prints.

### Hosting Models in JupyterLite

Model bundling is opt-in and applies to both the xeus and Pyodide sites. Download models into `models/<namespace>/<model>/` with the `hf` task (a whole repository, including `onnx/`), then build with `-m`:

```bash
pixi run hf Xenova/gpt2
pixi run jupyterlite -m
```

For one ONNX variant, name the files: the configuration, the tokenizer assets, any external data files and the weights, not only the weights:

```bash
pixi run hf HuggingFaceTB/SmolLM2-360M-Instruct -- \
  config.json generation_config.json tokenizer.json tokenizer_config.json \
  special_tokens_map.json vocab.json merges.txt onnx/model_q4.onnx
```

For models stored elsewhere, pass their `<namespace>/<model>/` tree with `-M /path/to/models` (outside `workspace/`, which the build recreates).

`-m` and `-M` copy the model files into each site at `files/models/<namespace>/<model>/`, after `jupyter lite build`, so they are not in the kernel's mounted files or the file browser. Every file is hosted, including all ONNX variants: download only the ones you load, or set `MODEL_DTYPES` to host only the first listed dtype each model has, for example `MODEL_DTYPES="q8 int8 fp32" pixi run jupyterlite -m`. A `files/models/manifest.json` lets `TextGenerator.create(...)` find the hosted models and load them over HTTP with caching and progress. A missing file is an error: nothing is downloaded from Hugging Face instead. Sources need a `<namespace>/<model>/config.json` layout (ZIP-only sources are not supported by the build), and a requested source that is missing or empty fails the build. Loading ZIPs from `local_models_path` and `export_models()` still work.

Every build also self-hosts Transformers.js: the version pinned by `TRANSFORMERS_VERSION` in `src/lmlite/js/index.js` and the onnxruntime-web files go into `vendor/transformers/` (cached in `~/.cache/jl-forge/lmlite-transformers/`). `lmlite.js` falls back to jsDelivr outside such a site. `OnnxModel` needs the Transformers.js file too, for the onnxruntime-web version and the wasm file paths, so a site that only runs ONNX models still ships it. If a site that has `version.txt` cannot load one of the files, the browser console says it is using jsDelivr. With `-m` the site makes no request to another host: `pytest tests/browser/test_self_hosted_site.py -m browser` checks it.

The site steps come from [jl-forge](https://github.com/decitre/jl-forge), pinned in `scripts/lite-build.sh` as `JL_FORGE_VERSION="~=0.10.1"` (breaking changes only in minor releases before 1.0: read its release notes when bumping). The script writes `jl-forge$JL_FORGE_VERSION` on one line, because jl-forge's weekly `consumers.yml` rewrites it. Since 0.7 and 0.8: `pyodide-wheels` solves with uv, so the Pyodide venv installs `uv`; `pyodide-dist --wheels-dir` keeps the Pyodide packages the bundled wheels need, so the Pyodide site fetches nothing from PyPI; and the Pyodide build venv installs the `audio` extra, to copy the `anywidget` frontend. The `images` and `audio` extras go to every jl-forge call that reads `pyproject.toml`.

Enable gzip or Brotli HTTP compression on your server and serve the original filenames; the build does not make `.gz` files. See [MODELS.md](MODELS.md#downloading-models) for which files to download and the matching `dtype`.

### Preparing Models for Another Hosted Site

The installed package includes `lmlite-models` (no checkout needed). It copies the assets of a `<namespace>/<model>/` source tree and writes `manifest.json`:

```bash
lmlite-models --source-dir /path/to/models --output-dir /path/to/site/files/models
```

- `--dtype q8 int8 fp32` hosts only the ONNX weights of the first listed dtype each model has, plus its other assets; a model with none fails. When a model has `onnx/model*.onnx` files, only those decide its dtypes.
- `--model Xenova/multilingual-e5-small:q8 --model HuggingFaceTB/SmolLM2-360M-Instruct:q4` hosts only the listed models, each at its dtype (a bare `--model ID` uses `--dtype`, or hosts every variant). A missing model fails.
- A model with no ONNX weights fails, instead of failing in the browser. Symlinks are copied as their target when it lies inside the model directory; others (such as a Hugging Face cache `snapshots/` tree) are skipped and named: dereference them first, for example with `cp -rL`.
- The output must be outside the source directory. Publish it over HTTP and pass its URL as `hosted_models_url` when automatic discovery does not apply.
- `--format zip` makes portable archives instead, cached in the source directory.

`python -m lmlite.model_assets` is the same CLI; `host_models` and `pack_models` are the Python API. The JupyterLite build calls `lmlite-models --format files` (with `--dtype $MODEL_DTYPES` when set) for `-m` or `-M`, so lmLite must be installed and the CLI on `PATH`; other builds do not need it.

## Troubleshooting

- **Models download every time:** check the console for Cache API availability; some privacy settings disable caching.
- **Out of memory:** try a smaller model such as `distilgpt2`, or reduce `max_new_tokens`.
- **CORS errors:** run from `http://localhost` or HTTPS, not `file://`.
- **"Failed to load text-generation model 'undefined'" on Pyodide:** a configuration conversion bug in old versions. Update lmlite, clear the browser's IndexedDB and Cache API, and restart the kernel.
