# `TextGenerator`, `Embedder` and `Classifier`: parameters, models and backends

## `TextGenerator.create()`

`TextGenerator` is for large language models: generation, chat, streaming and token probabilities.

```python
llm = await TextGenerator.create(
    generator_model="gpt2",           # or "distilgpt2", etc.
    backend="wasm",                   # "wasm" or "webgpu"
    backend_fallback=True,            # webgpu falls back to wasm when WebGPU is the problem (see below)
    dtype=None,                       # e.g. "fp32"
    dtype_fallbacks=None,             # retry order; takes precedence over dtype
    max_new_tokens=50,
    return_full_text=True,            # False returns only newly generated text
    temperature=0.7,
    top_k=50,
    do_sample=True,
    auto_detect_local=True,           # Discover hosted model files automatically
    hosted_models_url=None,           # Optional explicit HTTP models directory
    local_models_path="/drive/models",  # Portable ZIP import directory
    progress_callback=None,           # Called with a dict per loading event (see below)
    quiet=False,                      # No progress bar and no loading messages, for an app that has its own
)
```

`TextGenerator.create()` no longer takes `embedding_model`, `classification_model` or their backend and dtype options (removed in 0.15) and raises a `TypeError`: use `Embedder.create()` and `Classifier.create()`.

## `Embedder.create()` and `Classifier.create()`

```python
embedder = await Embedder.create(
    "all-MiniLM-L6-v2",               # the model
    backend=None,                     # None (Transformers.js chooses), "wasm", "webgpu" or "native"
    dtype=None,                       # pin the weights (e.g. "q8"); no dtype fallback
    auto_detect_local=True,
    hosted_models_url=None,
    local_models_path="/drive/models",
    progress_callback=None,
)

classifier = await Classifier.create(
    "distilbert-base-uncased-finetuned-sst-2-english",
    backend="wasm",                   # "wasm", "webgpu" or "native"
    dtype=None,                       # e.g. "fp32"
    dtype_fallbacks=None,             # retry order; takes precedence over dtype
    auto_detect_local=True,
    hosted_models_url=None,
    local_models_path="/drive/models",
    progress_callback=None,
)
```

Each class loads one model, so load only what you use: an `Embedder` next to an `TextGenerator` is two `create()` calls, and each is disposed on its own.

## Model selection

Pass full Hugging Face IDs (e.g. `Xenova/gpt2`, `my-org/my-model`) for explicit control, or pass short names to use the default `Xenova/` namespace.

## Backend and dtype selection

`backend="webgpu"` enables GPU inference for generation, classification and embeddings, when the model, dtype, runtime and browser support it. `Embedder.create()` leaves the device to Transformers.js when `backend` is `None`.

Model support depends on the current Transformers.js runtime and the ONNX/dtype files available for that model. If a model fails to load, check the Transformers.js WebGPU and dtype guides for compatible browser models.

The fastest generation dtype depends on the backend: `q4` on WebGPU, `fp16` (or `q8` for files over 2 GB) on WASM, where `q4` is 4 to 8× slower than `q8`. The default fallback order starts with `q8`, the slowest WebGPU choice, so pass `dtype="q4"` with `backend="webgpu"`. Measurements are in [MODELS.md](../MODELS.md#generation-dtype-selection).

### WebGPU fallback

`backend_fallback=True` (the default) applies to `TextGenerator`, `Embedder`, `Classifier`, `pipeline()` and `OnnxModel.load()`. With `backend="webgpu"`:

- A browser with no WebGPU adapter loads on WASM with no attempt on WebGPU.
- `TextGenerator` in Firefox also loads on WASM with no attempt on WebGPU: generation there took about 12 s per token on a Mac, where WASM answers a prompt in about 0.5 s (#246). `backend_fallback=False` keeps WebGPU.
- A load that fails for a reason specific to WebGPU is retried once on WASM, after the failed model is released: a lost device, a shader or buffer limit (Firefox's `Too many storage buffers` for `q4`), or `no available backend found [webgpu]`. This is decided by the wording of the error, so an unusual message is not retried and fails as before.
- A `pipeline()` run that raises a WebGPU-specific error (an `OrtRun()` shader or pipeline failure, as on Firefox for macOS) is retried once on WASM: the pipeline is released, the same model loads on WASM, and later runs stay there. `backend` and `backend_fallback_reason` say so. A run that returns nothing without an error (seen on a Galaxy S20: no result, an empty list, or empty text) is retried the same way, so a truly empty photo or a silent recording costs one more run on WASM, and WASM's answer is the one you get. `TextGenerator.generate()` and `chat()` do the same, but a streamed run (`stream`, `tokens`) is not retried, because it has already handed out tokens. `Embedder.embed()` (an empty vector counts as nothing) and `Classifier.classify()` do the same. `OnnxModel.run()` retries a WebGPU error the same way, on a WASM session of the same bytes (read again from the cache when the model came from a URL), and `model_info()` then reports `wasm`; it does not look for empty output, since a zero-size output can be right for a bare model.
- A network error, running out of memory or a missing file is not retried: it would fail on WASM too, and a retry would hide a dropped download.
- `backend="wasm"` and `backend="native"` never fall back.

What it costs you:

- **It can be much slower.** A pinned `dtype` stays pinned, so a `q4` model that fell back runs on WASM, where `q4` is 4 to 8 times slower than `q8`. Without a pinned `dtype` the default order is `q8`, `int8`, `fp32`; task pipelines on WebGPU try `fp32` first (it measured 2 to 20 times faster than `q8` there, but downloads about 4 times more).
- **A failure can take longer to show.** A model that fails on both backends loads twice, and the error you get is the WASM one, followed by the WebGPU one.
- **The backend can differ from what you asked for.** Read `llm.backend` (`Embedder.backend` for the embedding device, `OnnxModel.model_info()["backend"]`) and `backend_fallback_reason`. A message is printed when loading ends, unless `quiet=True`. Pass `backend_fallback=False` for benchmarks, for proofs that inference ran on the GPU, and for parity checks.
- **A second load can run a small device out of memory** if the failed session's WebGPU buffers are not freed in time (#45).
- **An `OnnxModel` may not run on WASM.** A model that needs an operator the WASM backend lacks, or that is too large for WASM, fails there instead; and the speed and numerical results can differ between backends.
- **A software adapter** (a CPU emulation of WebGPU) counts as an adapter, so it does not fall back and can be slower than WASM.

## `pipeline()` on images: `image_size`

`await pipeline("object-detection", model="detr-resnet-50", image_size=480)` resizes the shorter side of each image to 480 pixels before inference, instead of the model's own size. DETR's is 800, so a 640 x 480 camera photo is scaled up to about 1067 x 800 first, and inference costs more than the photo needs. Measured on WASM on an Apple M-series Mac (single-threaded, Chromium), with the same objects found:

| Photo | default (800) | `image_size=480` |
|---|---|---|
| two cats, 640 x 480 | 5.6 s | 2.1 s |
| a person, 480 x 360, and a table, 522 x 374 | 5.3 s | 1.2 s |

A smaller photo gains more, and 320 took about a tenth of the default time with slightly lower scores and one extra weak box in a test (#126). It is a positive integer, and only models whose image processor resizes by the shorter side take it (DETR does; a model with a fixed height and width, such as ViT, raises an error naming `image_size`). The longest edge keeps the model's own ratio to the shorter one. It applies to `pipeline()` only; try it on your own photos, because the detections can change.

If you hit ONNX runtime errors such as `Missing required scale ... DequantizeLinear` on WASM, try `backend="webgpu", dtype="fp32"` or set `dtype_fallbacks=["fp32"]` to avoid quantized variants.

```python
# WebGPU for generation with fp32
llm = await TextGenerator.create(
    generator_model="gpt2",
    backend="webgpu",
    dtype="fp32"
)

# WASM generation, and WebGPU embeddings in a second model
llm = await TextGenerator.create(generator_model="gpt2", backend="wasm")
embedder = await Embedder.create("all-MiniLM-L6-v2", backend="webgpu")
```

When a generator or task model fails to load, the `RuntimeError` keeps the runtime's own message and adds the stage (`load`, or `warm up` for the one-token test that follows a generator load), the backend, the dtypes tried and the Transformers.js and onnxruntime-web versions. A message that says the runtime ran out of memory (for example `RangeError: Out of memory` on WASM) means the model is too large for the browser or device, not that it is unsupported: try a smaller model or dtype, close other tabs or reload. A message that says a fetch failed (`Load failed` in Safari, `Failed to fetch` in Chrome, `NetworkError` in Firefox) means a file could not be downloaded or loaded, and says nothing about whether the model is supported: try again, look at the browser's network tab, and if it fails with `webgpu` only, try `wasm`. The same applies at the warm-up stage. Embedding and classification models keep their shorter messages.
