# Models for `lmlite`

Browser-friendly models for `lmlite` (Transformers.js v4), which of them were run for each task, and their licences. `lmlite` accepts full model IDs (`Xenova/gpt2`, `my-org/my-model`) or short names (`gpt2`, which means `Xenova/gpt2`).

## Semantic similarity (embeddings)

1. [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2): small English sentence embeddings for search, ranking and grouping. A good start when size and latency matter. Split long documents into passages.
2. [`Xenova/all-mpnet-base-v2`](https://huggingface.co/Xenova/all-mpnet-base-v2): stronger English embeddings, with a larger download and slower inference. Not multilingual. Avoid its q8 weights (`0.1` average cosine error against fp32, see [NATIVE.md](NATIVE.md)): pin `dtype="fp16"`.

### Embedding dtype selection

`Embedder.create(model, dtype="q8")` loads that dtype only and never retries another. Without `dtype`, Transformers.js picks its default. `backend="wasm"` or `"webgpu"` picks the device. `"webgpu"` falls back to `"wasm"` when there is no WebGPU adapter or the load fails for a WebGPU-specific reason (see [WebGPU fallback](reference/parameters.md#webgpu-fallback)); `backend_fallback=False` fails instead.

```python
from lmlite import Embedder

embedder = await Embedder.create("Xenova/all-MiniLM-L6-v2", dtype="q8")
vector = await embedder.embed("A short sentence to compare.")
```

For hosted models, bundle the matching weights and any external data files: `q8` typically selects `onnx/model_quantized.onnx` and `fp32` `onnx/model.onnx`. A missing file fails the load, with no fallback to another dtype or the Hub.

`embed()` returns a flat vector (attention-mask-weighted mean pooling, then L2 normalization). To compare with stored vectors, match the model snapshot, dtype, tokenizer, pooling and normalization, and add model-card prefixes yourself (E5's `query: ` and `passage: `). Even then results are not bit-identical across runtimes: regenerate stored vectors and recalibrate thresholds when you change any of these.

## Text classification

1. [`Xenova/distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english): English `POSITIVE` or `NEGATIVE`, trained on movie reviews, so weaker elsewhere. No neutral label, not a topic classifier.
2. [`Xenova/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/Xenova/bert-base-multilingual-uncased-sentiment): one to five stars for product reviews in English, Dutch, German, French, Spanish and Italian. Heavier than DistilBERT.
3. [`Xenova/toxic-bert`](https://huggingface.co/Xenova/toxic-bert): English toxicity labels (toxic, obscene, threat, insult, identity hate) that can overlap. It can be biased and miss context: use human review for consequential decisions.

```python
classifier = await Classifier.create("toxic-bert")
labels = await classifier.classify("example text", top_k=2)
```

## Task pipelines (for `pipeline(task, model=...)`)

Transformers.js runs only models with ONNX weights and a supported architecture. Models in the `Xenova` and `onnx-community` namespaces usually work, but the task and architecture decide: an unsupported one fails with `Unsupported model type`. `model_task(model)` returns the Hub's task and `model_info(model, task=...)` lists the files and download size before you load.

Each task was run with the model below, in a real browser, by the opt-in test in the last column (see [DEVELOPMENT.md](DEVELOPMENT.md)). Other models of the same task are likely to work but were not tried. Licences are the Hub's for the Xenova repository or its base model, as of November 2026: read the model card before shipping.

| Task | Tested model | Licence | Tests |
|------|--------------|---------|-------|
| `zero-shot-classification` | [`Xenova/mobilebert-uncased-mnli`](https://huggingface.co/Xenova/mobilebert-uncased-mnli) | none stated on the Hub | `task-smoke`, `map-smoke` |
| `translation` | [`Xenova/opus-mt-en-fr`](https://huggingface.co/Xenova/opus-mt-en-fr) | Apache-2.0 | `task-smoke` |
| `automatic-speech-recognition` | [`Xenova/whisper-tiny.en`](https://huggingface.co/Xenova/whisper-tiny.en) | Apache-2.0 | `task-smoke` |
| `audio-classification` | [`onnx-community/Musical-Instrument-Classification-ONNX`](https://huggingface.co/onnx-community/Musical-Instrument-Classification-ONNX) (95 MB quantized) | MIT | `audio-classification-smoke` |
| `text-to-speech` (or `text-to-audio`) | [`Xenova/mms-tts-eng`](https://huggingface.co/Xenova/mms-tts-eng) | **CC-BY-NC-4.0: non-commercial use only** | `speech-smoke` |
| `image-classification` | [`Xenova/vit-base-patch16-224`](https://huggingface.co/Xenova/vit-base-patch16-224) | Apache-2.0 | `task-smoke`, `map-smoke` |
| `zero-shot-image-classification` | [`Xenova/clip-vit-base-patch32`](https://huggingface.co/Xenova/clip-vit-base-patch32) | MIT | `task-smoke` |
| `image-feature-extraction` | [`Xenova/dinov2-small`](https://huggingface.co/Xenova/dinov2-small) | Apache-2.0 | `task-smoke` |
| `object-detection` | [`Xenova/detr-resnet-50`](https://huggingface.co/Xenova/detr-resnet-50) | Apache-2.0 | `task-smoke`, `vision-notebook-smoke` |
| `background-removal` | [`Xenova/modnet`](https://huggingface.co/Xenova/modnet) (6.6 MB quantized) | Apache-2.0 | `image-output-smoke` |
| `depth-estimation` | [`onnx-community/depth-anything-v2-small`](https://huggingface.co/onnx-community/depth-anything-v2-small) (27 MB quantized) | Apache-2.0 | `image-output-smoke` |
| `image-segmentation` | [`Xenova/detr-resnet-50-panoptic`](https://huggingface.co/Xenova/detr-resnet-50-panoptic) with `dtype="fp32"` (172 MB; **not** the 44 MB quantized default, which returns wrong masks, and not `fp16`, which can fail with `std::bad_alloc` in a fresh page) | Apache-2.0 | `image-output-smoke` |
| `image-to-image` | [`Xenova/swin2SR-lightweight-x2-64`](https://huggingface.co/Xenova/swin2SR-lightweight-x2-64) (7 MB quantized) | Apache-2.0 | `image-output-smoke` |

### Notes on the tested models

- **`Musical-Instrument-Classification-ONNX`**: a wav2vec2 classifier for nine sounds (acoustic guitar, bass guitar, drum set, electric guitar, flute, hi-hats, keyboard, trumpet, violin) on 16 kHz audio. The tests check the bridge and the result format with a synthetic tone. By hand, on four Commons clips with `q8`, the top answer was right for the guitar, trumpet and violin and wrong for the flute (trumpet), with best scores of only 0.26 to 0.33: show the top three. `fp32` (379 MB) was no more confident, and `fp16` failed to load (not investigated). Four clips are a spot check.
- **`mobilebert-uncased-mnli`**: small English NLI model, fast. Use short, distinct labels; scores are relative to your labels, not probabilities. For accuracy try `Xenova/distilbert-base-uncased-mnli` or `Xenova/nli-deberta-v3-xsmall`.
- **`opus-mt-en-fr`**: one language pair; others are `Xenova/opus-mt-<src>-<tgt>`. Multilingual models such as `Xenova/nllb-200-distilled-600M` take `src_lang` and `tgt_lang` but are much larger.
- **`whisper-tiny.en`**: English only, about 40 MB quantized. `Xenova/whisper-tiny` and `-base` are multilingual (`language`, `task="translate"`). Larger ones are slow and memory-heavy in a browser. It transcribes a file or URL; the microphone notebook feeds it an `AudioRecorder` WAV, but no test transcribes a real recording.
- **`mms-tts-eng`**: a VITS model, one English voice, 16 kHz. A hosted copy (`hosted_models_url`, see [hosted models](guides/models-and-cache.md#hosted-models-discovery)) needs `config.json`, `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `special_tokens_map.json`, `added_tokens.json`, `quantize_config.json` and `onnx/model_quantized.onnx` (38 MB); `speech-smoke` loads exactly that with no Hub request. Other languages are `Xenova/mms-tts-<language>`, with the same non-commercial licence.
- **Vision models:** `vit-base-patch16-224` has the 1,000 ImageNet classes. `detr-resnet-50` names only the 80 COCO classes. `dinov2-small` returns one vector per image (the CLS token; its export has no pooler). `clip-vit-base-patch32` ranks labels you give at call time. `modnet` returns a cut-out with an alpha channel, Depth Anything V2 small a depth image plus raw values, Swin2SR a 2x upscale padded to its window (slightly wider than twice the input).
- **`detr-resnet-50-panoptic`** gives one mask per segment. On the two-cats photo, `fp32` finds two `cat`s, two `remote`s and a `couch`; the default `q8` returns one `cat` covering 97% of the photo; `fp16` fails with `std::bad_alloc` unless an earlier run grew the WebAssembly memory. Its config names only object classes, so background segments come back as `LABEL_<id>`.

### Untested, and known not to work

- **Expected to work, not tried:** `Xenova/siglip-base-patch16-224` (zero-shot image classification) and `Xenova/yolos-tiny` (object detection), both Apache-2.0.
- **`Xenova/speecht5_tts`** (MIT) fails in Transformers.js 4.3.2 on the first call ("Missing the following inputs: speaker_embeddings, encoder_hidden_states, output_sequence"), with `fp32` and `q8`, and with the speaker embeddings as a URL or a `Float32Array`.
- **Kokoro** (`onnx-community/Kokoro-82M-v1.0-ONNX`, Apache-2.0) is unsupported by the pipeline ("Unsupported model type style_text_to_speech_2"): it needs the `kokoro-js` package, which lmlite does not wrap.
- **MusicGen** and other sound generation: not tried (the Xenova MusicGen models are CC-BY-NC-4.0).
- **Other image-output models:** `briaai/RMBG-1.4` and `Xenova/segformer-b0-finetuned-ade-512-512` have a licence of `other` on the Hub, and `Xenova/dpt-hybrid-midas` is 533 MB: none tried. Mask generation (SAM) is not supported.
- **Native backend:** no pipeline task runs there; `pipeline()` raises `NotImplementedError`.

## Bare ONNX models (for `OnnxModel.load(...)`)

`OnnxModel` runs a single `.onnx` file with onnxruntime-web (WASM or WebGPU), or onnxruntime outside a browser. It needs no Hugging Face repository, `config.json` or tokenizer, so the Transformers.js limits above do not apply: a model runs if its operators are supported, and you write the pre- and post-processing in NumPy. These were run:

| Model | What it is | Licence | Where |
|-------|-----------|---------|-------|
| [UltraFace `version-RFB-320.onnx`](https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB) | 1.2 MB face detector, `(1, 3, 240, 320)` float32 in, scores and boxes out | MIT | `ch19_onnx-models.ipynb`, `onnx-notebook-smoke` |
| [`minishlab/potion-base-8M`](https://huggingface.co/minishlab/potion-base-8M) `onnx/model.onnx` | 30 MB static embedding model: token ids and offsets in, 256-number unit vectors out | MIT | [the guide](guides/onnx-models.md#a-static-embedding-model-potion); by hand, not in a test |
| `tests/fixtures/onnx/scale_add.onnx` and `scale_add_fp16.onnx` | 150-byte `y = x * 2 + b` models, dynamic batch | repository licence | `onnx-smoke`, `xeus-onnx-smoke` |

Limits: external data files (`.onnx_data`) are not supported, and the whole file must fit in browser memory (over 2 GB cannot load). `float16` runs on WASM, and on WebGPU only with `shader-f16`. A bare `.onnx` often has no licence: pass `licence="..."` to `OnnxModel.load()` and read it back from `model_info()`. Some popular detector weights are non-commercial: check before you ship.

To host a bare model with a site, put it at `files/models/<namespace>/<model>/model.onnx` and list `<namespace>/<model>` in the site's `files/models/manifest.json`; `OnnxModel.load("<namespace>/<model>")` then loads it. See [Run a bare ONNX model](guides/onnx-models.md).

## Text to image: a recipe, not a pipeline task

Transformers.js has no text-to-image task, so `pipeline()` has none either. [`ch20_text-to-image.ipynb`](https://github.com/decitre/lmlite/blob/main/notebooks/ch20_text-to-image.ipynb) runs SD-Turbo with `OnnxModel` on a hardware GPU. The model is licensed for non-commercial research only. The measurements, the licence and why this stays a recipe are in [Text to image: a recipe, not a pipeline task](explanation/text-to-image.md).

## Text generation (for `TextGenerator.create(generator_model=...)`)

1. [`Xenova/gpt2`](https://huggingface.co/Xenova/gpt2): English text completion, not instruction-tuned (a question may be continued, not answered). Repetition and invented facts: a baseline for demos.
2. [`Xenova/distilgpt2`](https://huggingface.co/Xenova/distilgpt2): a smaller GPT-2, for light continuation demos. Not for factual questions or structured extraction.
3. [`Xenova/TinyLlama-1.1B-Chat-v1.0`](https://huggingface.co/Xenova/TinyLlama-1.1B-Chat-v1.0): a compact chat model that needs much more browser memory than GPT-2 or SmolLM2-360M; the download depends on the dtype. Use its chat format; reasoning and facts are limited.
4. [`HuggingFaceTB/SmolLM2-360M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct): a small instruction-tuned model for short answers, simple rewriting and basic extraction. Its `model_q4.onnx` is the fastest on WebGPU but slow on WASM (see [Generation dtype selection](#generation-dtype-selection)). Validate its output.

### Generation dtype selection

The fastest dtype depends on the backend, and the two backends want opposite choices:

- **WebGPU: use `q4`.** It is the fastest variant on every model measured (`q4f16`, where available, was as fast), 10 to 15× faster than `q8`. `q8` is the slowest WebGPU choice, slower than `q8` on WASM, yet it is first in the default fallback order: pass `dtype="q4"` with `backend="webgpu"`. Firefox cannot run 4-bit models on WebGPU (its 9-storage-buffer limit is one short of what the kernels need); use `fp16` there.
- **WASM: avoid `q4`.** WASM 4-bit kernels are 4 to 8× slower than `q8` and 7 to 11× slower than `fp16`. Use `fp16` when the model's fp16 file is under 2 GB (it runs as fast as fp32 at half the download), otherwise `q8`, which is first in the default fallback order. A single file over 2 GB cannot load in a browser at all (`ArrayBuffer size exceeds the supported range`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="generation-dtype-speed-dark.png">
  <img src="generation-dtype-speed.png" alt="Generation speed in tokens per second by dtype (q4, q8, fp16, fp32) for SmolLM2-135M, SmolLM2-360M and TinyLlama-1.1B on WebGPU and WASM. WebGPU q4 points sit in the top-left quadrant (small download, fast); WASM q4 and WebGPU q8 fall below 10 tokens per second; WASM fp16 and fp32 are fast but larger downloads.">
</picture>

The chart is regenerated with `uv run scripts/plot_generation_dtypes.py`. The same data:

Seconds to generate 32 greedy tokens in Chrome 156 on an Apple M-series Mac (WASM single-threaded, models served locally, so download time is excluded). Sizes in parentheses are the q4 / q8 / fp16 / fp32 files:

| model | backend | `q4` | `q8` | `fp16` | `fp32` |
|---|---|---|---|---|---|
| SmolLM2-135M-Instruct (182 / 137 / 270 / 540 MB) | WASM | 4.35 | 0.98 | **0.59** | 0.57 |
| | WebGPU | **0.20** | 2.39 | 0.45 | 0.55 |
| SmolLM2-360M-Instruct (388 / 365 / 725 MB) | WASM | 12.5 | 2.25 | **1.16** | |
| | WebGPU | **0.29** | 4.12 | 0.74 | |
| TinyLlama-1.1B-Chat (910 / 1101 / 2200 MB) | WASM | 43.1 | **5.72** | too large | |
| | WebGPU | **0.49** | 7.58 | too large | |

The WASM pattern holds in other browsers. SmolLM2-135M on WASM takes 4.9 / 1.0 / 0.69 / 0.61 s in Safari 26.6 and 4.6 / 1.2 / 0.58 / 0.56 s in Firefox 159 (q4 / q8 / fp16 / fp32). On WebGPU, Safari takes 0.58 s with `q4` and 5.8 s with `q8`. These `q4` files are barely smaller than `q8` (larger for SmolLM2-360M): one more reason to skip 4-bit on WASM.

On a device with little memory, pass a `dtype` whose file is small: file sizes, not names, tell what fits (see [Memory limits in browsers](explanation/memory-limits.md)).

### Chrome's built-in model

5. Gemini Nano, with `backend="chrome-prompt-api"` (Chrome only; `generator_model` is just a label). Chrome downloads and runs it, so lmLite fetches no weights, but it has no `max_new_tokens`, no `do_sample` and no `chat_tokens()`. See [Backends and the bridge](explanation/backends-and-bridge.md#a-fourth-way-chromes-built-in-model).

Three short chat prompts on each model, streamed, in Chrome 159 on an Apple M3 Pro (macOS 26.6), median of the three:

| model | backend | first chunk (s) | answer (s) | characters/s |
|---|---|---|---|---|
| SmolLM2-360M-Instruct | WebGPU `q4` | 0.06 | 0.36 | 417 |
| SmolLM2-360M-Instruct | WASM `q8` | 0.92 | 2.31 | 40 |
| TinyLlama-1.1B-Chat | WebGPU `q4` | 0.10 | 0.85 | 343 |
| TinyLlama-1.1B-Chat | WASM `q8` | 1.85 | 11.29 | 26 |
| Gemini Nano | built-in | 0.21 | 1.89 | 165 |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="generation-benchmark-dark.png">
  <img src="generation-benchmark.png" alt="Bar charts of time to first chunk, time to answer and characters per second for SmolLM2-360M and TinyLlama-1.1B on WebGPU and WASM, and Gemini Nano. Gemini Nano is about four times faster than the same models on WASM and about half the speed of WebGPU q4.">
</picture>

Gemini Nano is about four times faster than the ONNX models on WASM and about half as fast as WebGPU `q4`. Its three answers followed the instructions better than the other models' (a correct definition, a working one-liner, three one-sentence uses); SmolLM2 repeated itself once and TinyLlama over-wrote the one-liner. Judge the quality yourself: the script prints every answer.

Read it with care. It is one machine and one browser, three prompts, and no repeats. The ONNX models were capped at 64 new tokens and Nano has no cap, so the answer time and characters per second favour the capped models a little. Nano loaded in 16 s from Chrome's own copy; the ONNX load times (60 to 190 s) include the download, so they are not comparable. Run it yourself with `scripts/benchmark_generation.py` ([Generation benchmark](DEVELOPMENT.md#generation-benchmark)), and redraw the chart with `uv run scripts/plot_generation_benchmark.py results.json`.

## Downloading models

The `hf` Pixi task downloads into `models/<namespace>/<model>/`. Without a file list it downloads the whole repository, including every ONNX variant. Pass filenames after `--` to get only what one dtype needs: the configuration, the complete `tokenizer.json` (so no `vocab.json`, `merges.txt` or `special_tokens_map.json`), one ONNX file, and any external `.onnx_data` files the model has. An ONNX file alone is not enough.

```bash
pixi run hf HuggingFaceTB/SmolLM2-360M-Instruct -- \
  config.json generation_config.json \
  tokenizer.json tokenizer_config.json \
  onnx/model_q4.onnx
```

```python
llm = await TextGenerator.create(generator_model="HuggingFaceTB/SmolLM2-360M-Instruct", backend="webgpu", dtype="q4")
```

The same shape works for the other generation models:

| Model | ONNX file | `dtype` | Weights |
|---|---|---|---|
| `Xenova/gpt2` | `onnx/model.onnx` | `fp32` | about 501 MB |
| `Xenova/distilgpt2` | `onnx/model.onnx` | `fp32` | about 330 MB |
| `Xenova/TinyLlama-1.1B-Chat-v1.0` | `onnx/model_q4.onnx` | `q4` | about 910 MB |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | `onnx/model_q4.onnx` (WebGPU) or `onnx/model_fp16.onnx` (WASM) | `q4` or `fp16` | 388 or 725 MB |

The older `decoder_*` files are not needed. TinyLlama `q4` needs no `.onnx_data` file; that variant was not confirmed by the earlier smoke run, which used the default fallback order. Bundling one dtype requires selecting it, since the default order does not include every variant. Downloads add files without removing earlier ones: use a clean directory to bundle only the listed files.

To put the files in a site (`pixi run jupyterlite -m`), host them elsewhere, or serve them with `hosted_models_url`, see [Hosting Models in JupyterLite](DEVELOPMENT.md#hosting-models-in-jupyterlite) and [Hosted Models Discovery](guides/models-and-cache.md#hosted-models-discovery). `chat()` needs `tokenizer_config.json` for its template ([generate and chat](guides/generate-and-chat.md)).

## Notes

- A model that is not listed may still work: `model_info()` shows its files before you download. A non-commercial licence (for example MMS-TTS) limits what you can ship, whatever lmlite supports.
- Support depends on the Transformers.js v4 runtime, the available ONNX files, the `backend` and the dtype files in the repository.
- For generation and classification the default dtype fallback order is `["q8", "int8", "fp32"]`. `dtype` selects one; a nonempty `dtype_fallbacks` list takes precedence over `dtype`.
- Embeddings use Transformers.js's default dtype unless `Embedder.create(..., dtype=...)` pins one, and a pin never falls back.
