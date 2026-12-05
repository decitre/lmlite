# Text to image: a recipe, not a pipeline task

Transformers.js 4.3.2 has no text-to-image task. [`ch20_text-to-image.ipynb`](https://github.com/decitre/lmlite/blob/main/notebooks/ch20_text-to-image.ipynb) runs a diffusion model with `OnnxModel` instead: the CLIP tokenizer through `tokenizer()`, three ONNX models on WebGPU, and the scheduler in NumPy.

| Model | Licence | Files |
|-------|---------|-------|
| [`schmuell/sd-turbo-ort-web`](https://huggingface.co/schmuell/sd-turbo-ort-web) (SD-Turbo, float16) | **Stability AI Non-Commercial Research Community License**: research and non-commercial use, no production use, not through a hosted service | `unet/model.onnx` 1,733 MB, `text_encoder/model.onnx` 681 MB, `vae_decoder/model.onnx` 99 MB |

Distributing the weights for download (as the Hub does) is allowed; offering them through your own service is not. Do not bundle them into a published site (`jupyterlite -m`): the notebook downloads them into the reader's browser. The original `stabilityai/sd-turbo` now has the newer Community License (July 2024, commercial use allowed below US $1,000,000 revenue, with registration), but this conversion ships the Non-Commercial Research one (November 2023). Under both, the generated images are not under the model's terms. I am not a lawyer: read the licence.

## Measured

Apple M-series Mac, 18 GB, Chromium on the Metal GPU (`shader-f16`, 4 GB buffers), Pyodide 0.29, onnxruntime-web 1.31 dev, weights served locally, 512 x 512, one denoising step. Ranges are three runs on one machine; memory is the resident total of all browser processes.

| | |
|:--|:--|
| Download from the Hub | 2.4 GB, 7 minutes |
| Load | text encoder 2.1 to 2.6 s, UNet 7.0 to 8.2 s, decoder 0.4 to 0.5 s |
| First image | 2.8 to 4.3 s (shader compilation included) |
| Next images | 2.5 to 3.4 s |
| Peak browser memory | 6.6 to 7.2 GB (the renderer 6.2 to 6.6 GB; GPU memory on Apple silicon is shared and mostly not counted) |
| JavaScript heap | 1.8 to 1.9 GB used, of 3.8 GB |
| WebAssembly backend | fails to load the UNet: `failed to allocate a buffer of size 1733430199` |
| Software WebGPU adapter (default headless Chromium) | fails: `Program Transpose requires f16 but the device does not support it` |
| `OnnxModel.load(..., cache=True)` for the UNet | nothing stored in the Cache API of the test profile (incognito-like, small quota), so it is downloaded again on each kernel; a normal profile was not tested |

## Decision

**Keep it as a documented recipe. Do not add a `text-to-image` task to `pipeline()`, and do not drop it.** A task would promise what lmlite cannot check:

- It needs a hardware GPU with float16 shaders, 1.7 GB buffers and about 7 GB of browser memory: a recent laptop, not most phones or tablets. It fails on WebAssembly and on a software adapter.
- The 2.4 GB download repeats on every kernel unless the browser stores it.
- The model is non-commercial, so lmlite cannot ship or host it.
- Each model family has its own tokenizer padding, scheduler and decoder scaling (here: pad token `!`, Euler with `trailing` spacing, latents scaled by 0.18215): a task needs one implementation per family.

Revisit if a smaller model with a permissive licence appears, or Transformers.js adds a text-to-image pipeline. Not tried: [`danyalmalik/bk-sdm-small-2m-ONNX-WebGPU`](https://huggingface.co/danyalmalik/bk-sdm-small-2m-ONNX-WebGPU) (OpenRAIL-M, 1.4 GB, about 25 steps with guidance), `lwanming/sd-turbo-ort-web` (tagged `openrail`, but the same SD-Turbo weights: a repackaged copy's tag does not change the licence) and `stabilityai/sdxl-turbo` (`other`).
