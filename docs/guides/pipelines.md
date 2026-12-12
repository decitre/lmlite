# Run task pipelines

`pipeline(task, model=...)` (also `TextGenerator.pipeline(...)`) loads a Transformers.js task and returns an awaitable callable. It runs everything except text generation, embeddings and text classification, which keep `TextGenerator.create()`, `Embedder` and `Classifier`. Supported tasks are in `lmlite.SUPPORTED_TASKS`:

- text and audio: `"zero-shot-classification"`, `"translation"`, `"automatic-speech-recognition"`, `"audio-classification"`, `"text-to-speech"` (or `"text-to-audio"`)
- vision: `"image-classification"`, `"zero-shot-image-classification"`, `"image-feature-extraction"`, `"object-detection"`
- image output: `"background-removal"`, `"depth-estimation"`, `"image-segmentation"`, `"image-to-image"`

Any other name raises a `ValueError` that lists them.

```python
from lmlite import pipeline

classifier = await pipeline("zero-shot-classification", model="mobilebert-uncased-mnli")
result = await classifier("This notebook runs in a browser", candidate_labels=["technology", "sports"])
# {'sequence': 'This notebook runs in a browser', 'labels': ['technology', 'sports'], 'scores': [0.93, 0.07]}

translator = await pipeline("translation", model="opus-mt-en-fr")
await translator("Hello, how are you?", max_new_tokens=64)
# {'translation_text': 'Bonjour, comment allez-vous ?'}
await translator(["Hello!", "Goodbye!"])
# [{'translation_text': 'Bonjour !'}, {'translation_text': 'Au revoir !'}]

transcriber = await pipeline("automatic-speech-recognition", model="whisper-tiny.en")
await transcriber("https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/jfk.wav")
# {'text': ' And so my fellow Americans ask not what your country can do for you...'}

clip = await pipeline("zero-shot-image-classification", model="clip-vit-base-patch32")
await clip(jpeg_bytes, candidate_labels=["a photo of a person's face", "a photo of food"])
# [{'label': 'a photo of food', 'score': 0.97}, {'label': "a photo of a person's face", 'score': 0.03}]

detector = await pipeline("object-detection", model="detr-resnet-50")
await detector(jpeg_bytes, threshold=0.5)
# [{'label': 'cat', 'score': 0.99, 'box': {'xmin': 11, 'ymin': 54, 'xmax': 316, 'ymax': 472}}, ...]

await classifier.dispose()
```

**Speed on images.** An image pipeline resizes the photo to its model's own size, and DETR's is large (the shorter side becomes 800 pixels, so a 640 x 480 photo is scaled up). Pass `image_size=480` to skip that: on WASM it took a third to a fifth of the time with the same objects found, and on a phone a photo went from about 25 s to about 9 s. See [`image_size`](../reference/parameters.md#pipeline-on-images-image-size).

The models each task was tested with, their licences and the ones that do not work are in [MODELS.md](../MODELS.md#task-pipelines-for-pipelinetask-model).

Loading options are those of `TextGenerator.create()`: `backend`, `dtype`, `dtype_fallbacks`, `hosted_models_url`, `auto_detect_local` and `local_models_path`. Model names, hosted files, caching, progress and `export_models()` work the same way. Load failures name the task, model and backend.

Image tasks accept encoded bytes (JPEG, PNG, WebP, GIF, BMP), an HTTP(S) URL, a path in the JupyterLite file system, a `uint8` NumPy array `(H, W, 3)` or `(H, W, 4)`, a PIL image, or a list of these. Prefer encoded bytes: they cross the bridge as one buffer (a 250 px JPEG is about 15 KB, against 190 KB of RGB pixels). Bytes that are not an image raise a `ValueError`. NumPy arrays and PIL images need `pip install 'lmlite[images]'` (also a site-build extra); bytes and URLs need nothing. Image tasks are not available in the native backend. Detectors can return a lot, so call a pipeline once per image, or use `map()`.

The four image-output tasks return PNG bytes (`IPython.display.Image(data=png)` shows them); `as_array=True` returns a `uint8` NumPy array `(height, width, channels)` instead. The PNG is encoded in the browser with `OffscreenCanvas`, so Pillow is not needed. Raw depth values (`predicted_depth`) are a float32 NumPy array, or nested lists without NumPy. Results are large (for the 612 x 408 test photo: cut-out 381 KB, depth values 1 MB, 2x upscale 2.5 MB), so use `map()` for many photos; it runs these tasks one photo per call.

Text to speech returns a `Speech`: `samples` (a `float32` NumPy array, or an `array.array("f")` without NumPy), `sampling_rate`, `duration` and `to_wav()` (16-bit mono WAV bytes). In a notebook cell it shows an audio player. A call takes one text and raises `TypeError` for a list: use `map()`, which returns one `Speech` per text. Only models that Transformers.js runs through its text-to-speech pipeline work. `Xenova/mms-tts-eng` is tested (CC-BY-NC-4.0, non-commercial); `speecht5_tts` and Kokoro fail (see [MODELS.md](../MODELS.md#untested-and-known-not-to-work)); sound generation such as MusicGen is not covered. The voice can be hosted with a site: a models directory whose `manifest.json` lists `Xenova/mms-tts-eng` and its files (see [MODELS.md](../MODELS.md#notes-on-the-tested-models)) lets `pipeline("text-to-speech", model="Xenova/mms-tts-eng", hosted_models_url=...)` load with no Hub request.

Speech recognition and audio classification accept an HTTP(S) URL (CORS must allow it), a path to a PCM WAV file, WAV bytes, or mono float samples at 16 kHz. WAV is decoded in Python, mixed to mono and resampled to 16 kHz. The kernel has no `AudioContext`, so URLs must point to WAV files: convert MP3, OGG or M4A first. Whisper works in 30-second windows: pass `chunk_length_s=30` for longer recordings.

## Many inputs: `map()`

`await pipe.map(inputs, batch_size=8, progress_callback=None, on_error="raise", **options)` runs the task over any iterable of inputs with the loop in JavaScript: one call from the notebook, progress while it stays responsive. Each input is whatever the task accepts alone; keyword arguments are task options.

```python
bar = widgets.IntProgress(max=len(photos))
results = await classifier.map(photos, batch_size=8, progress_callback=lambda done, total: setattr(bar, "value", done), top_k=3)
```

- `batch_size` inputs go to each Transformers.js call (`1` runs one by one, still in JavaScript). Speech recognition always runs one clip per call.
- `progress_callback(done, total)` runs after each batch.
- `on_error="raise"` raises the first error; `"skip"` leaves failed inputs out (results are shorter than the inputs); `"return"` puts an exception object in their place. A failed batch is retried input by input, so one bad image does not lose the others. An input that cannot be prepared in Python (undecodable bytes, a missing file) counts as failed and as done.
- `await pipe.cancel()` stops after the current batch, and `map()` returns the results so far. The pipeline stays usable; one `map()` runs at a time.
- Batched results can differ from single calls by rounding, because batches are padded together.

## Recording the microphone

`lmlite.audio.AudioRecorder` is an [anywidget](https://anywidget.dev/) with a Record/Stop button, for notebooks on a laptop or tablet. Install it with `pip install 'lmlite[audio]'` (also a site-build extra).

```python
from lmlite.audio import AudioRecorder

recorder = AudioRecorder()
recorder                           # tap Record, speak, tap Stop
wav = await recorder.wait()        # the last recording, waiting for one if there is none (recorder.clear() to forget it)
text = (await transcriber(wav))["text"]
```

The kernel is a Web Worker and cannot open the microphone, so the widget records on the page (`globalThis.lmLite.AudioRecorder`: `MediaRecorder`, then `AudioContext` to decode and resample) and returns a 16 kHz mono 16-bit WAV, which speech recognition takes as bytes. The page must be on HTTPS or localhost, and the browser asks for permission the first time. The recording reaches the kernel as base64 text in the `recording` trait (`audio` is the decoded bytes), because in xeus-python a binary trait set by the browser never arrives.

`recorder.info` describes the last recording: `seconds`, `peak` (0 to 1; near 0 is silence), `channels`, `sampleRate`, `mimeType`, and the `raw` option and `gain` applied. The widget says when a recording is silent. Check the system input level first (at 0 on macOS in Firefox it recorded pure silence), then the selected input and the browser permission. One more cause: the browser's echo cancellation, noise suppression and gain control mix the input to mono first, so a stereo input with opposite-polarity channels becomes exact silence (reproduced in Chromium with a test file, not on real hardware). Tick **Raw input** to turn that processing off, keep the channels and level a quiet recording to a peak of 0.9 (at most 20x); the price is no noise suppression.

## Taking a photo with the camera

`lmlite.camera.CameraCapture` is an [anywidget](https://anywidget.dev/) with Start camera, Take photo and Stop camera buttons and a Rear/Front choice, for notebooks on a laptop, tablet or phone. Install it with `pip install 'lmlite[camera]'` (also a site-build extra).

```python
from lmlite.camera import CameraCapture

camera = CameraCapture()
camera                              # Start camera, aim, Take photo
jpeg = await camera.wait()          # the last photo, waiting for one if there is none (camera.clear() to forget it)
detections = await detector(jpeg, threshold=0.6)   # any image pipeline takes the bytes
```

The photo is a JPEG of at most 1024 pixels on the longer side, taken from the page's video preview. Like the recorder, the widget works on the page, which must be on HTTPS or localhost, and the browser asks for camera permission the first time. "Rear camera" is a preference: a device with one camera uses it. `camera.info` holds `width`, `height` and `bytes`. The photo reaches the kernel as base64 text in the `photo` trait (`image` is the decoded bytes), for the same reason as the recording. It shows one photo at a time with no live detection: each detection is one pipeline call, a few seconds with `detr-resnet-50` on WebAssembly.

A pipeline in a browser kernel is slower than native inference, especially sequence-to-sequence tasks (translation, speech recognition), which decode token by token. WebGPU can help where the browser, model and dtype support it. Each pipeline holds its model in browser memory: call `dispose()` before loading the next.
