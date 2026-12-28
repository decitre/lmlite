# Why WebGPU is not the default

lmLite loads models on WebAssembly (`backend="wasm"`) unless you ask for `backend="webgpu"`. WebGPU can be much faster, but the evidence so far says it is not faster for everyone, and a bad case can crash the page. The decision and its history are in [#114](https://github.com/decitre/lmlite/issues/114).

## What was measured

- **Task pipelines** (detection, translation, speech) at their default dtype were not faster on WebGPU than on WASM on an Apple M-series Mac. The default `q8` is slow on WebGPU, so a task on WebGPU now tries `fp32` first (2 to 20 times faster on that Mac, a larger download).
- **Generation with `q4`** is where WebGPU wins on that Mac: SmolLM2-135M took 0.20 s for 32 tokens, against 0.98 s for `q8` on WASM (about 5x).
- **The same test on a Galaxy S20 FE** (Chrome 158, Adreno 6xx) went the other way: 135M with `q4` on WebGPU took 2.4 to 3.1 s per prompt, against 1.4 to 2.0 s for `q8` on WASM (1.5 to 1.8x slower). Loading SmolLM2-360M with `q4` on WebGPU crashed the Chrome tab, repeatedly.
- **Object detection on the S20** ran on WebGPU and returned an empty result for every photo; WASM found the objects.
- **An iPad (A16, iPadOS 27.2.1, Safari)** ran 135M `q4` on WebGPU without trouble, but gained little: about 2x by the third prompt, none on the first. Detection at `fp32` took 2.7 s against 9.7 s at `q8`. The tab restarted once in a page that had run several models.
- **A Mac with Safari 26.6** ran `q4` generation on WebGPU with no gain over `q8` on WASM, while detection took 0.22 s (about 5x faster than WASM in Chromium).
- **Two Windows laptops with Intel gen-9 graphics** (Edge 159) gained little with `q4`: slower or faster on the first prompt depending on the model, and 1.2 to 2x faster by the third. An NVIDIA GTX 1650 in one of them was about 6.5x faster by the third ([#174](https://github.com/decitre/lmlite/issues/174)).
- **Firefox 162.0.1 on the Mac** failed in three ways: `q4` and `fp16` generation fail at load, `q8` generation hangs on the first `generate()` (#246), and detection fails at run. The last one raises, so the retry catches it.

## Why a default does not follow from that

- **`q4` is the fast WebGPU dtype and a bad WASM one** (4 to 8x slower than `q8`), so a WebGPU default needs a `q4`-first dtype order that is wrong whenever WebGPU is missing or fails.
- **`q4` does not run everywhere.** Firefox's 9-storage-buffer limit is one short of what its kernels need, and an iPad refused the 329 MB DistilGPT-2 `q4` file with `std::bad_alloc` (#45). See [generation dtype selection](../MODELS.md#generation-dtype-selection).
- **The failures that lmLite can catch are handled** with or without a default: a load that fails, a run that raises, a run that returns nothing are retried once on WASM (see [WebGPU fallback](../reference/parameters.md#webgpu-fallback)). On the S20 that retry fixes detection, at about 14 s extra on the first photo.
- **The two that it cannot catch are the problem.** A slow GPU gives correct but slower results, so nothing fails. A crashed tab is not an exception, so nothing runs afterwards.
- **WebGPU text can differ from WASM text.** Greedy output differed between the Mac's WebGPU and the S20's WebGPU, while WASM `q8` was identical on both.

## What a default would need

Results on more devices (an iPhone, other phones, AMD GPUs, Linux desktops), and a way to choose by adapter, because a crash cannot be detected afterwards. One phone against one Mac was not enough to tell the winners from the losers. The crash step on the S20 is also unknown: [#161](https://github.com/decitre/lmlite/issues/161) has the checklist for finding it.

## What to do instead

On a desktop with a real GPU, ask for it: `backend="webgpu"` with `dtype="q4"` for generation. Elsewhere, stay on WASM with `fp16` or `q8`. Real-device results are in [RUNTIME.md](../RUNTIME.md#observed-on-real-devices).
