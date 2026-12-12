# Tuning With the Native Backend

Tuning means picking an embedding model, a dtype, a threshold or margin and calibration texts: many runs over the same inputs, which are slow and hard to automate in a browser. The native backend (`pip install 'lmlite[native]'`) loads the same ONNX files and `tokenizer.json` in CPython with onnxruntime. Tune headless, then ship the result to the browser unchanged. The browser stays the source of truth.

## Why tune natively

Median latency per `embed()` on an Apple M-series laptop: Chromium with ONNX Runtime Web (wasm, single thread, as lmlite serves it) against native onnxruntime 1.31.1 on the CPU. "Short" is the median over the 120 parity texts (mostly under 20 tokens), "long" one ~250-token passage.

| model | browser short | browser long | native short | native long | speedup (long) |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 (fp16) | 5.2 ms | 122 ms | 1.1 ms | 13 ms | 9× |
| bge-small-en-v1.5 (fp16) | 10.0 ms | 248 ms | 2.1 ms | 26 ms | 10× |
| multilingual-e5-small (fp16) | 12.0 ms | 276 ms | 2.3 ms | 29 ms | 10× |
| paraphrase-multilingual-MiniLM-L12-v2 (fp16) | 9.8 ms | 280 ms | 2.1 ms | 29 ms | 10× |
| all-mpnet-base-v2 (fp16) | 34.4 ms | 832 ms | 6.0 ms | 77 ms | 11× |

Native is also scriptable (pytest, CI, notebooks, next to numpy or pandas), repeatable (sweeping thresholds over thousands of labelled pairs takes seconds) and the same API: `Embedder.create(...)`, `Classifier.create(...)` and `TextGenerator.create(...)` with greedy `generate()` behave as in the browser, so tuning code moves to a notebook as is.

## What transfers exactly, and what does not

`scripts/native_parity_report.py` measured every model and dtype below over `tests/fixtures/parity/texts.json`: 120 texts (short queries, long passages, 22 languages, emoji, code, empty input). Drift is `1 - cos` between the browser and native vectors for the same text; error is `1 - cos` against native fp32, which matches browser fp32 to about `1e-12`.

| model | dtype | size | drift max | texts drifting over 1e-4 | error vs fp32 (mean) |
|---|---|---|---|---|---|
| all-MiniLM-L6-v2 | q8 | 23 MB | 1e-2 | 9/120 | 1e-2 |
| | fp16 | 45 MB | 7e-8 | 0/120 | 6e-7 |
| | fp32 | 90 MB | 8e-13 | 0/120 | 0 |
| bge-small-en-v1.5 | q8 | 34 MB | 3e-3 | 11/120 | 5e-3 |
| | fp16 | 67 MB | 1e-7 | 0/120 | 6e-8 |
| | fp32 | 133 MB | 4e-13 | 0/120 | 0 |
| multilingual-e5-small | q8 | 118 MB | 3e-3 | 29/120 | 4e-3 |
| | fp16 | 235 MB | 5e-8 | 0/120 | 6e-8 |
| | fp32 | 470 MB | 2e-13 | 0/120 | 0 |
| paraphrase-multilingual-MiniLM-L12-v2 | q8 | 118 MB | 4e-3 | 21/120 | 5e-3 |
| | fp16 | 235 MB | 9e-9 | 0/120 | 6e-7 |
| | fp32 | 470 MB | 1e-13 | 0/120 | 0 |
| all-mpnet-base-v2 | q8 | 110 MB | **0.18** | 35/120 | **0.1** |
| | fp16 | 218 MB | 4e-8 | 0/120 | 8e-6 |
| | fp32 | 436 MB | 7e-13 | 0/120 | 0 |

- **fp32 and fp16 transfer exactly** for practical purposes: a threshold tuned natively makes the same decisions in the browser.
- **q8 does not.** These models quantize activations to 8 bits at runtime, and the browser and native float kernels differ by about one rounding step. Most texts are identical, but a value on a rounding edge lands in the next step and the error grows through the later layers, leaving a tail of texts that drift by up to q8's own error. Session options and onnxruntime versions do not remove it. A decision within the drift of a threshold can flip either way.
- **all-mpnet-base-v2 q8 is unusable** (mean error 0.1 against fp32): use fp16 or fp32.
- **Generation:** greedy (`do_sample=False`) fp32 output matches token for token. int8 logits drift by up to about 1, which picks a different token at near-ties. Sampled output never matches: the random generators differ.

## Choosing the dtype you ship

Browser latency does not depend on the dtype: the wasm kernels run q8, fp16 and fp32 within 3% of each other on the four small models, and q8 is 8% slower on all-mpnet-base-v2 (long input: 898, 832 and 827 ms). Quantization saves download and memory, not time.

| ship | when |
|---|---|
| **fp16** (recommended) | Tuned results must hold in the browser. Half fp32's download, same accuracy and latency. |
| q8 | Download size is the hard limit (first visit on mobile data). Leave every threshold a margin of at least the q8 drift above (about `5e-3` for most models, `1.5e-2` for MiniLM-L6), or tune with the browser as the reference. |
| fp32 | Exact bit-level parity, or a model without fp16 weights. |

The browser caches downloads, so the size difference matters once per user and model.

## Browser latency: cross-origin isolation

A page served with the COOP and COEP headers runs wasm on several threads, 2.5 to 3.5x faster than the single-threaded browser numbers above (lmlite does not send them). The measurements per browser and kernel are in [Cross-origin isolation](explanation/cross-origin-isolation.md).

## Guide: from native tuning to a browser deployment

### 1. Get the model files

Download the files the browser will load into `./models/<id>/`, so native and browser read the same bytes (`pixi run hf <model>` fetches every dtype):

```bash
hf download Xenova/multilingual-e5-small --local-dir models/Xenova/multilingual-e5-small \
  --include "*.json" "onnx/model_fp16.onnx" "onnx/model.onnx"
```

### 2. Tune natively

```python
import numpy as np
from lmlite import Embedder

embedder = await Embedder.create(
    "Xenova/multilingual-e5-small",
    backend="native",
    dtype="fp16",  # the dtype you will ship
    local_models_path="models",
)

anchors = {"transport": ["query: train station", "query: airport terminal"], "health": ["query: a pharmacy"]}
labelled = [("query: coach station for long distance buses", "transport"), ("query: where can I buy medicine", "health")]

anchor_vectors = {label: np.array([await embedder.embed(t) for t in texts]) for label, texts in anchors.items()}
def best(vector):
    scores = {label: float((vectors @ vector).max()) for label, vectors in anchor_vectors.items()}
    return max(scores, key=scores.get), scores

for text, expected in labelled:
    label, scores = best(np.array(await embedder.embed(text)))
    print(text, label == expected, scores)
```

`embed()` returns unit vectors, so a dot product is the cosine. Sweep thresholds or margins over your labelled set, keep the best, and note how close the nearest decisions sit to it.

### 3. Check that the tuning transfers

Two checks run the same inputs in Chromium and natively:

```bash
# Drift, dtype error and latency for your model on the parity corpus (or --texts your.json)
pixi run python scripts/native_parity_report.py Xenova/multilingual-e5-small --dtypes fp16

# Gate check: identical accept/reject decisions at your tuned margin
LMLITE_TEST_EMBEDDING_MODEL=Xenova/multilingual-e5-small LMLITE_PARITY_MARGIN=0.05 pixi run native-parity
```

If a decision sits closer to the threshold than the drift for your dtype, move to fp16 or widen the margin.

### 4. Ship to the browser

Use the same model id and dtype in the notebook, and host the same files with the site (see [Hosted Models Discovery](guides/models-and-cache.md#hosted-models-discovery)):

```python
embedder = await Embedder.create("Xenova/multilingual-e5-small", dtype="fp16")
```

Set `dtype` explicitly: without it the browser picks the Transformers.js default (q8 on wasm), which is not what you tuned.

## Parity test data

`tests/fixtures/parity/texts.json` (120 texts) is the corpus behind the numbers above; the report script and your own checks can use it with `--texts`.

A next step would be to publish **browser baseline vectors**: the Chromium embeddings of this corpus per model and dtype (about 0.2 MB each at 384 dimensions), keyed by the Transformers.js version and the ONNX file sha256. Native-only CI and downstream projects could then check drift without a browser, and regenerate only when the pin or the model changes.
