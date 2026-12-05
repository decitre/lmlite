# Memory limits in browsers

Whether a model loads depends on the memory the browser gives the page, and that differs by device, browser version and even reload. The cases below are what lmLite has met. Most come from one iPad ([#45](https://github.com/decitre/lmlite/issues/45)), so treat the numbers as examples.

## Where the limits come from

- **One file over 2 GB cannot load at all** (`ArrayBuffer size exceeds the supported range`). A model must be small enough, or split into files that are, which is why `fp16` is the WASM choice below 2 GB and `q8` above it.
- **onnxruntime-web copies the model file into a shared WebAssembly memory** while it creates a session, on WebGPU as well as on WASM. The memory has a maximum, and a file near that maximum fails with `std::bad_alloc` ("Can't create a session").
- **That maximum is set by the browser.** On an iPad (A16) in Safari a shared memory was accepted at 1 GB and refused at 2 GB. onnxruntime-web asks for 4 GB, so it cannot start there unmodified.
- **Big pipelines need more than the file.** The text-to-image recipe peaked at 6.6 to 7.2 GB of browser memory on a Mac (see [Text to image](text-to-image.md)).

## What lmLite does

- **A smaller maximum.** The site builds (the demo and the apps) patch onnxruntime-web to try 4, 2, 1 GB and then 512 MB instead of only 4 GB. The build stops if upstream changes the line it patches.
- **Weight packing off.** When the browser refuses a 2 GB shared memory, `lmlite.js` creates sessions with `disable_prepacking`. With packing on, DistilGPT-2 `q8` needs more than 1 GB and fails with `std::bad_alloc`; with it off it loads in a 1 GB heap, at the same speed in the measurement. Packing cannot be switched off after a failed attempt, which leaves the heap used, so the check is made once per page.
- **No quiet move to a bigger file.** A memory error is not retried on the next dtype in the fallback list, because that file is usually larger.
- **Not for every install.** A package install that loads onnxruntime-web from jsDelivr gets the packing change only: its 4 GB request is not patched.

`wasm-memory-smoke` tests this: it makes Chromium refuse shared memory above 1 GB and checks that the patched files start and DistilGPT-2 `q8` generates (see [DEVELOPMENT.md](../DEVELOPMENT.md)).

## What fits: DistilGPT-2 on the iPad

| dtype | file | result |
|---|---|---|
| `q8` | 85 MB | WASM: loads and generates |
| `fp16` | 165 MB | WebGPU: loads, 24 tokens in 1.9 s |
| `q4f16` | 165 MB | WebGPU: loads, 24 tokens in 1.5 s |
| `q4` | 329 MB | WebGPU: `std::bad_alloc` |
| `fp32` | 330 MB | WebGPU: `std::bad_alloc` |

File sizes, not dtype names, tell what fits: DistilGPT-2's `q4` is as large as its `fp32`. The default order (`q8`, `int8`, `fp32`) is a poor guess on WebGPU, so on a small device pass a `dtype` whose file is small.

## Not measured

Other models and iPads, `fp16` and `q4f16` on WASM, and whether a device with more memory accepts a larger maximum. A page that runs out of memory can also be killed with no exception, as the Galaxy S20 FE tab did with SmolLM2-360M `q4` ([why WebGPU is not the default](webgpu-default.md)); the cause of that crash is not known.
