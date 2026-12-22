# Backends and the Python/JavaScript bridge

This page explains why lmLite behaves the way it does across backends and kernels. The guides and the reference say what to call; this says why the results differ.

## One API, three ways to run a model

In a browser kernel a model runs in onnxruntime-web, on `wasm` or `webgpu`. Outside a browser, `pip install 'lmlite[native]'` runs the same ONNX files with native onnxruntime, for fast headless tuning (see [Run natively for tuning](../guides/native-backend.md)). The browser is the source of truth: `tests/browser/test_native_parity.py` checks that the native backend agrees with it.

The fastest generation dtype depends on the backend: `q4` on WebGPU, `fp16` (or `q8` for files over 2 GB) on WASM, where `q4` is 4 to 8 times slower than `q8`. The default fallback order starts with `q8`, the slowest WebGPU choice, so pass `dtype="q4"` with `backend="webgpu"`. The measurements are in [the model guide](../MODELS.md#generation-dtype-selection). Why WebGPU is still opt-in: [Why WebGPU is not the default](webgpu-default.md).

## A fourth way: Chrome's built-in model

`backend="chrome-prompt-api"` (Chrome only, text generation only) hands the prompt to Gemini Nano, which the browser downloads and runs itself. Only the first step differs from the ONNX path:

```
TextGenerator.generate / chat / chat_stream
                    │
        BrowserRuntime (JavaScript)
          ┌─────────┴───────────────────────┐
  backend="wasm" or "webgpu"        backend="chrome-prompt-api"
          │                                 │
  Transformers.js pipeline          LanguageModel (Chrome)
  ONNX files from the Hub,          Gemini Nano, downloaded
  cached by lmLite                  and managed by Chrome
          │                                 │
  onnxruntime-web                   Chrome's on-device runtime
```

| | ONNX pipeline (`wasm`, `webgpu`) | `chrome-prompt-api` |
|---|---|---|
| Model | any text-generation ONNX model you name | Gemini Nano only; the version is Chrome's choice |
| Download | files in lmLite's cache, which you can export | one model for the whole browser, started by a click |
| Browsers | Chrome, Firefox, Safari | Chrome, on supported hardware |
| Streaming, `cancel()` | yes | yes |
| `chat_tokens()` (probabilities) | yes | no |
| `max_new_tokens`, `do_sample` | yes | no (the API has neither) |
| [JSON Schema output](../guides/generate-and-chat.md#json-schema-output-chrome-prompt-api) | no | yes |
| Embeddings, classification, tasks | yes | no |

The kernel runs in a Web Worker, and Chrome offers the Prompt API only on the page, so `create()` shows a widget that runs the model on the page, as the microphone widget runs the recorder there. The calls do not travel as widget messages: some JupyterLite kernels, the hosted site's among them, deliver those only between cells, and a cell that waits for the model needs its replies at once. They go over a `BroadcastChannel` between the page and the kernel's worker instead. It must stay on screen, and Chrome may ask for a click on its button to start the download.

Measure the speed with `scripts/benchmark_generation.py` ([Generation benchmark](../DEVELOPMENT.md#generation-benchmark)).

## When WebGPU fails: why fallback works the way it does

With `backend="webgpu"` and `backend_fallback=True`, lmLite moves to WASM when WebGPU is the problem. [The reference](../reference/parameters.md#webgpu-fallback) lists the cases; this is the reasoning.

- **It tests the error, not the device.** There is no reliable way to ask a browser whether WebGPU will run a model, so lmLite tries it and reads the error. A lost device, a shader or buffer limit and `no available backend found [webgpu]` count as WebGPU failures. Out of memory and fetch errors do not: they fail on WASM too, and a retry would hide a dropped download or a model that is too large. The match is on the wording of the message, so an unusual message is not retried and fails as it did before.
- **It releases before it retries.** The failed model is freed first, so the WASM copy does not sit next to the half-built WebGPU one. On a small device that matters (see [Memory limits](memory-limits.md)).
- **It imports a fresh Transformers.js after a failed WebGPU run.** A failed WebGPU run leaves onnxruntime-web in a state where a session created afterwards, even a WASM one, fails with the same error. A fresh copy starts clean. This works for the vendored bundle of a site build and for the jsDelivr copy of a package install alike: both are the same self-contained file, with onnxruntime-web's JavaScript inside.
- **It retries once, and later runs stay on WASM.** A second attempt on WebGPU would pay the failure again on every call. `backend` and `backend_fallback_reason` tell what happened.
- **Empty output counts as a failure.** On a Galaxy S20 FE, WebGPU detection ran without an error and returned nothing. The price is that a photo with truly nothing in it, or a silent recording, costs one more run on WASM, and WASM's answer is the one you get.
- **Streamed and cancelled runs are not retried.** A stream has already handed out tokens, and a cancelled run was cancelled on purpose.
- **A bare `OnnxModel` does not look for empty output,** because a zero-size output can be right for a model lmLite knows nothing about.

What it cannot do: catch a crashed tab or a slow GPU. See [why WebGPU is not the default](webgpu-default.md).

## Why quantized results differ between backends

Quantized (`q8`/`int8`) embeddings are not bit-identical across backends. These models quantize activations at runtime (`DynamicQuantizeLinear`), and onnxruntime-web and native onnxruntime float kernels differ by about one ulp. Usually that changes nothing, but a value sitting on a rounding edge lands in the next uint8 step, and the error compounds layer after layer. On `Xenova/multilingual-e5-small` q8, most vectors match to `1 - cos < 1e-7`, while a tail of inputs drifts up to about `4e-3`. That is the same size as q8's own error against fp32 (mean `3.5e-3`), and session options (graph optimization level, threads) do not reduce it. If a cosine gate or parity test needs the backends to agree, use `Embedder.create(..., dtype="fp16")` on both: it measured `1 - cos < 1e-7` across backends, sits within `2e-7` of fp32, and is half fp32's size (235 MB vs 470 MB; q8 is 118 MB). fp32 agrees to `1e-12`. Weight-only `q4` also agrees to `1e-12`, but at 399 MB with a larger error against fp32 (mean `1.3e-2`) it is not worth it for e5. Otherwise, leave q8 gates a margin of about `5e-3`. The same applies to greedy generation: int8 GPT-2 logits drift by up to about 1 between backends, enough to pick a different token at a near-tie, while fp32 matches token for token.

## The bridge

```
┌──────────────────────────────────────────────┐
│ Python kernel in the browser (JupyterLite)   │
│   xeus-python or Pyodide                     │
│                                              │
│   from lmlite import pipeline, TextGenerator, ...      │
│   detector = await pipeline(...)             │
│   detections = await detector(photo)         │
└──────────────────┬───────────────────────────┘
                   │ the bridge: pyjs (xeus-python)
                   │            or pyodide.ffi (Pyodide)
┌──────────────────▼───────────────────────────┐
│ JavaScript in the page: lmlite.js            │
│   Transformers.js + ONNX Runtime Web         │
│   ├─ WebAssembly                             │
│   └─ WebGPU (optional)                       │
│   and the browser: Cache API, microphone,    │
│   camera                                     │
└──────────────────────────────────────────────┘
```

Outside a browser, `pip install 'lmlite[native]'` replaces the lower half with native onnxruntime.

A notebook kernel runs in a Web Worker, so Python reaches the browser's JavaScript runtime (`lmlite.js`, Transformers.js, onnxruntime-web) through a bridge: `pyodide.ffi` on Pyodide, `pyjs` on xeus-python. Four consequences follow from that.

- **No page APIs in the kernel.** A worker has no `<canvas>`, no `AudioContext` and cannot open the microphone. Images are encoded to PNG with `OffscreenCanvas`, and the microphone widget records on the page and sends the recording back (as base64 text in xeus-python, where a binary widget trait set by the browser never arrives).
- **Data crosses as one buffer per value.** Images, audio samples and ONNX tensors go over the bridge as raw buffers, not as nested lists; token ids as a JSON string. A call costs far less than a model run, so lmLite makes one call per input and, for `Pipeline.map()`, loops in JavaScript.
- **Callbacks.** A Python function passed to JavaScript is a proxy on Pyodide and an object on xeus-python; lmLite hides the difference for `progress_callback`.
- **The two kernels differ in small ways.** [Choosing a kernel](../RUNTIME.md#choosing-a-kernel-xeus-python-or-pyodide) lists them and recommends one.
