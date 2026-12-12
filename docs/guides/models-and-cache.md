# Models, cache and loading progress

## Hosted Models Discovery

Hosted models are discovered from the browser kernel's JupyterLite URL. If your kernel uses a URL that cannot identify the site root (for example, a blob URL), pass `hosted_models_url="https://your-host/path/to/site/files/models/"` to `TextGenerator.create(...)`.

The site's `files/models/manifest.json` is looked up on every load, and it is optional: a site that hosts no models answers 404 (asked once). A host that answers 5xx or fails the request, as GitHub Pages does now and then, is retried up to three times; if the manifest still cannot be read, lmLite logs a console warning and loads from the Hub, as for a site without hosted models. An explicit `hosted_models_url` is held to a working manifest and raises after the same retries, and a manifest that arrives but is invalid raises in both cases.

Hosted trees represent a single snapshot: explicit revisions other than `@main` use the existing model-resolution path rather than the hosted snapshot. `auto_detect_local=False` disables automatic model-source discovery. Clear the model cache after changing files in a hosted snapshot if you want to force fresh downloads.

```python
# Explicit hosted models URL
llm = await TextGenerator.create(
    generator_model="gpt2",
    hosted_models_url="https://my-site.com/files/models/",
    auto_detect_local=True
)
```

To check where a model would load from without loading it, `await hosted_base("org/name")` returns the hosted base URL serving that model (for example `"https://my-site.com/files/models/"`), or `None` when it is not hosted. It accepts `hosted_models_url=` and starts the lmLite bridge if needed.

On a site built with `scripts/lite-build.sh`, Transformers.js and its WebAssembly runtime load from the site, so hosted models work where jsDelivr and huggingface.co are blocked. Elsewhere, Transformers.js loads from jsDelivr.

## Model Info, Cache Status and Loading Progress

Inspect a model before loading it:

```python
from lmlite import TextGenerator, model_info

info = await model_info("HuggingFaceTB/SmolLM2-360M-Instruct", backend="wasm", dtype="fp16")
print(info.cache_status, info.download_bytes)
for f in info.files:
    print(f["name"], f["size"], f["cached"])

llm = await TextGenerator.create(
    generator_model="HuggingFaceTB/SmolLM2-360M-Instruct",
    backend="wasm", dtype="fp16",
    progress_callback=lambda event: print(event),
)
```

`model_info(model, task=None, backend="wasm", dtype=None)` returns a `ModelInfo` built from the Transformers.js `ModelRegistry`. Pass the `task` you will load (`"text-generation"`, `"feature-extraction"` for embeddings, `"text-classification"`, or a `SUPPORTED_TASKS` entry). Without one, the model's Hub pipeline tag is used, which needs the network; a model without a tag reports `task=None` with `error` set. `await model_task(model)` returns only the tag (one Hub request, 5-second timeout), or `None` offline or for untagged models. `ModelInfo` has:

- `model_id`, `revision`, `task`, `backend` and `dtype`. Without a dtype it reports the first of `q8`, `int8` or `fp32` the model publishes, as `TextGenerator.create()` would try; `feature-extraction` keeps the Transformers.js default and reports `None`.
- `files`: the files the pipeline will fetch, each with `name`, `size` in bytes (or `None`) and `cached`.
- `cache_status`: `"cached"`, `"partial"`, `"not_cached"` or `"unknown"`.
- `download_bytes`: the sum of the file sizes, or `None` if any is unknown. It is a download size, not a memory estimate: lmLite does not estimate runtime memory.
- `error`: why the metadata is incomplete, or `None`.

Limits:

- `cache_status` reflects only the Transformers.js Cache API (`transformers-cache`), not the HTTP cache, IndexedDB, hosted JupyterLite files or ZIPs in `local_models_path`, though `TextGenerator.create()` can load from all of them. It is `"unknown"` when the Cache API is unavailable (for example outside a secure context).
- Offline, sizes of uncached files are `None`, and without an explicit `dtype` the lookup needs the network (`"unknown"` with `error` set): pass `dtype` to inspect cached models offline.
- Sizes come from the cache or a 1-byte range request to the Hub. Nothing is downloaded. The check runs in the browser's JavaScript runtime, in xeus-python and Pyodide alike.

`progress_callback` receives dicts with `model`, `status`, `file`, `loaded` and `total`. `status` is `"initializing"`, `"loading"`, `"progress"` (byte counts for `file`), `"warming up"`, `"ready"` (all models loaded) or `"error"`; an `"error"` event has an `error` message and the exception is still raised. The tqdm bar keeps working alongside, and reading a local ZIP shows only in the bar.

## Portable ZIP Import and Export

ZIPs are a portability feature, separate from the JupyterLite hosting build. Export every model an instance uses from the browser cache:

```python
await llm.export_models()
```

Archives go to `/drive/models/` as `model-<namespace>-<model>@<revision>.zip` and can be downloaded from JupyterLite. Without an explicit revision the name uses the latest Hub commit when available, else `main` (full SHAs are shortened to six characters).

`TextGenerator.create(...)` imports existing archives from `local_models_path` (default `"/drive/models"`) when no hosted model is selected. Opening one may fetch the whole compressed file before reading starts; entries are then read and cached one at a time. To prepare a hosted site, use individual files instead: see [Hosting Models in JupyterLite](../DEVELOPMENT.md#hosting-models-in-jupyterlite).

## Release Loaded Models

```python
await llm.dispose()
```

Every `TextGenerator`, `Embedder`, `Classifier` and `Pipeline` has a `dispose()` that releases its loaded models without deleting cached files: use it between model trials to free inference sessions and GPU resources. Await active loading, inference and export first; using and disposing one instance concurrently is not supported.

Disposal is repeatable. It is attempted for every loaded pipeline; a failure raises and leaves that pipeline available for a retry. A disposed instance rejects inference calls: create a new one to load from cache again. When memory is reclaimed depends on the browser, so reported memory may not drop at once.

## Clear Browser Model Cache

```python
from lmlite import clear_cache

result = await clear_cache()
print(result)
```

This removes all cached model files from the browser's cache, to force a re-download or rule out a cache problem.
