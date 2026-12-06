# Run a bare ONNX model

## Bare ONNX models

`OnnxModel` runs a single `.onnx` file that has no Hugging Face repository around it (no `config.json`, no tokenizer): a face or object detector, an OCR stage, a custom classifier. NumPy goes in, a dict of NumPy arrays comes out, and you do the pre- and post-processing in NumPy.

```python
import numpy as np
from lmlite import OnnxModel

model = await OnnxModel.load("models/detector.onnx", backend="wasm", licence="Apache-2.0")  # path, URL, bytes or hosted ID
model.inputs, model.outputs    # [{"name", "dtype", "shape"}], symbolic dimensions stay strings such as "batch"
outputs = await model.run({"input": blob.astype(np.float32)})
model.model_info()             # sha256, size, backend, execution provider, cache status, inputs, outputs, licence
await model.dispose()
```

- **Backend:** `"wasm"` or `"webgpu"` in a browser kernel (onnxruntime-web). With `"webgpu"`, a browser without WebGPU, or a session it cannot create, loads on WASM unless you pass `backend_fallback=False`; `model_info()` says which ran, and a model whose operators WASM lacks then fails (see [WebGPU fallback](../reference/parameters.md#webgpu-fallback)). Outside a browser, or with `backend="native"`, the same API runs onnxruntime from `pip install 'lmlite[native]'`.
- **Inputs:** `run()` raises an error naming the input for a missing or unknown name, a dtype mismatch (no silent casts: use `astype()`), a wrong rank, or a wrong size on a fixed axis. Dynamic dimensions accept any size. Use one `run()` per image: each call crosses the bridge once, and outputs can be large (about 1 MB per image for a 16,800-anchor detector).
- **Many inputs:** `await model.map(feeds, progress_callback=None, on_error="raise")` runs each feed dict of an iterable or async iterable (so a generator that decodes one image at a time never holds them all) and returns the outputs in order. `progress_callback(done, total)` runs after each input (`total` is `None` for a generator). `on_error` is as for `Pipeline.map()`: `"raise"`, `"skip"` or `"return"` (an exception object in its place, so one bad input does not end the run). `await model.cancel()` stops after the current input and returns the outputs so far. Unlike `Pipeline.map()` the loop runs in Python, one bridge call per input, because a call costs far less than the inference.
- **Browser files:** a path is read in Python and sent as bytes; a URL is fetched by the browser and kept in the Cache API (`cache=False` turns that off) until `clear_cache()`. `cached_models()` lists it with a `model_id` of `None`; the cache widget does not. `model_info()["cache_status"]` is `"cached"`, `"downloaded"` or `None`. `sha256="..."` requires a hash: a mismatch raises, and a stale cached copy is dropped and fetched again. External data files are not supported, and the whole file must fit in browser memory.
- **Hosted IDs:** a `namespace/model` ID not ending in `.onnx` is hosted: list it in `files/models/manifest.json` (or the manifest at `hosted_models_url=`) and put the file at `files/models/<id>/model.onnx`. Outside a browser, give a path or URL.
- **float16** works. On WebGPU it needs an adapter with `shader-f16`, or the run fails; WASM has no such requirement. Headless Chromium has a software adapter without float16 unless you pass the flags that select the GPU.
- **A large example:** [`ch20_text-to-image.ipynb`](https://github.com/decitre/lmlite/blob/main/notebooks/ch20_text-to-image.ipynb) runs three float16 models (a 1.7 GB UNet among them); the numbers and limits are in [the explanation](../explanation/text-to-image.md).

## A static embedding model: POTION

A static embedding model (Model2Vec, such as `minishlab/potion-base-8M`, MIT) embeds a text as the mean of one vector per token: no transformer, about a millisecond a text. `Embedder` cannot load it (it feeds `input_ids` and `attention_mask`); POTION's ONNX file takes `input_ids` (all texts' ids in one flat list) and `offsets` (where each text starts) and returns unit vectors. `tokenizer()` and `OnnxModel` cover it:

```python
import numpy as np
from lmlite import OnnxModel, tokenizer

tok = await tokenizer("minishlab/potion-base-8M")
model = await OnnxModel.load(
    "https://huggingface.co/minishlab/potion-base-8M/resolve/main/onnx/model.onnx", backend="wasm", licence="MIT"
)

async def embed(texts):
    ids = [tok.encode(text) for text in texts]  # no special tokens, as Model2Vec does
    offsets = np.cumsum([0] + [len(i) for i in ids[:-1]]).astype(np.int64)
    out = await model.run({"input_ids": np.array([t for i in ids for t in i], dtype=np.int64), "offsets": offsets})
    return out["embeddings"]  # (len(texts), 256), unit length

vectors = await embed(["Is there music playing?", "Will it rain in Vienna tonight?"])
```

- **Checked by hand** in Pyodide on WASM, not in a test: the vectors equal the NumPy mean of the `embeddings` table (largest difference 0.0 on 12 texts) and match `model2vec`'s `StaticModel.encode` to 4.5e-8; 12 texts take about 15 ms, with the same vectors as one at a time.
- **Size:** `potion-base-8M` is one 30 MB file, English only. `potion-multilingual-128M` (about 500,000 tokens) is too big as it is: cut its table to the tokens you need.
- **Empty text** has no vector to average: do not pass one.
- **Against `all-MiniLM-L6-v2`** on 12 tool-routing questions it was close and about 40 times faster per text, with no gain in size ([router tests](https://github.com/decitre/lmlite/issues/89)). Use `Embedder` when you need the better model and can afford about 7 ms a text.
