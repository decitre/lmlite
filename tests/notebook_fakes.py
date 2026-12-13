# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""The fake models, browser and network the notebook tests run the notebooks against."""

import asyncio
import json
import sys
import types
from unittest.mock import AsyncMock

import pytest

from lmlite import SUPPORTED_TASKS, ModelInfo


def _png(width, height):
    """The start of a PNG file: its signature and an IHDR chunk, which is all the notebooks read."""
    import struct

    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I4sII", 13, b"IHDR", width, height) + b"\x08\x06\x00\x00\x00"


def fake_microphone(monkeypatch):
    """The recorder widget hands over a short WAV, as if the user had recorded and tapped Stop."""
    pytest.importorskip("anywidget")
    import io
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x01" * 16000)
    info = {
        "seconds": 0.5,
        "peak": 0.4,
        "channels": 2,
        "sampleRate": 48000,
        "mimeType": "audio/webm",
        "raw": True,
        "gain": 2.2,
    }

    async def wait(self):
        self.info = info  # what the browser sends before the recording itself
        return buffer.getvalue()

    async def request(self, prompt, timeout=None, max_seconds=None):
        return await wait(self)

    monkeypatch.setattr("lmlite.audio.AudioRecorder.wait", wait)
    monkeypatch.setattr("lmlite.audio.AudioRecorder.request", request)


def fake_camera(monkeypatch):
    """The camera widget hands over a small JPEG, as if the user had started the camera and taken a photo."""
    pytest.importorskip("anywidget")
    pytest.importorskip("PIL")
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), "gray").save(buffer, format="JPEG")

    async def wait(self):
        self.info = {"width": 64, "height": 48, "bytes": len(buffer.getvalue())}
        return buffer.getvalue()

    async def request(self, prompt, timeout=None):
        return await wait(self)

    monkeypatch.setattr("lmlite.camera.CameraCapture.wait", wait)
    monkeypatch.setattr("lmlite.camera.CameraCapture.request", request)


def fake_onnx_notebook_world(monkeypatch):
    """OnnxModel returns one confident face; urllib serves the model, a Commons listing and a photo."""
    np = pytest.importorskip("numpy")
    models = []

    class FakeOnnxModel:
        disposed = False
        inputs = [{"name": "input", "dtype": "float32", "shape": [1, 3, 240, 320]}]
        outputs = [{"name": "scores", "dtype": "float32", "shape": [1, 4420, 2]}]

        @classmethod
        async def load(cls, source, **options):
            assert source.endswith("version-RFB-320.onnx") and options["backend"] == "wasm"
            models.append(cls())
            return models[-1]

        def model_info(self):
            return {"size": 1270727, "backend": "wasm", "execution_provider": "wasm", "cache_status": "downloaded"}

        async def run(self, feeds):
            assert feeds["input"].shape == (1, 3, 240, 320) and feeds["input"].dtype == np.float32
            scores = np.zeros((1, 4420, 2), np.float32)
            scores[0, :3, 1] = [0.9, 0.8, 0.1]  # two overlapping faces, then noise
            boxes = np.zeros((1, 4420, 4), np.float32)
            boxes[0, :2] = [[0.25, 0.25, 0.75, 0.75], [0.26, 0.26, 0.76, 0.76]]
            return {"scores": scores, "boxes": boxes}

        async def dispose(self):
            self.disposed = True

    fake_commons(monkeypatch)
    monkeypatch.setattr("lmlite.OnnxModel", FakeOnnxModel)
    return models


def fake_diffusion_models(monkeypatch):
    """Three OnnxModels with SD-Turbo's input and output signatures; each run checks the dtypes it was given."""
    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")  # the notebook makes its PNG with Pillow
    models = []
    signatures = {
        "text_encoder": ({"input_ids": ("int32", [1, 77])}, "last_hidden_state", (1, 77, 1024)),
        "unet": (
            {
                "sample": ("float16", [1, 4, 64, 64]),
                "timestep": ("int64", [1]),
                "encoder_hidden_states": ("float16", [1, 77, 1024]),
            },
            "out_sample",
            (1, 4, 64, 64),
        ),
        "vae_decoder": ({"latent_sample": ("float16", [1, 4, 64, 64])}, "sample", (1, 3, 512, 512)),
    }

    class FakeDiffusionModel:
        def __init__(self, part):
            inputs, output, self.shape = signatures[part]
            self.part, self.disposed, self.calls = part, False, 0
            self.inputs = [{"name": name, "dtype": dtype, "shape": shape} for name, (dtype, shape) in inputs.items()]
            self.outputs = [{"name": output, "dtype": "float32", "shape": list(self.shape)}]

        @classmethod
        async def load(cls, source, **options):
            assert source.endswith("/model.onnx") and options["backend"] == "webgpu" and options["cache"] is False
            models.append(cls(source.rsplit("/", 2)[-2]))
            return models[-1]

        async def run(self, feeds):
            self.calls += 1
            assert {i["name"]: i["dtype"] for i in self.inputs} == {k: str(v.dtype) for k, v in feeds.items()}
            assert not self.disposed
            return {self.outputs[0]["name"]: np.zeros(self.shape, np.float32)}

        async def dispose(self):
            self.disposed = True

    monkeypatch.setattr("lmlite.OnnxModel", FakeDiffusionModel)
    return models


def fake_commons(monkeypatch):
    """urllib serves Wikimedia Commons listings and photos: thumbnails alternate 64 and 80 pixels wide, so a fake
    detector can find something in one kind and nothing in the other (and fail on a 96 pixel one)."""
    pil = pytest.importorskip("PIL.Image")
    import io
    import urllib.parse
    import urllib.request

    def photo(width):
        buffer = io.BytesIO()
        pil.new("RGB", (width, 48)).save(buffer, format="JPEG")
        return buffer.getvalue()

    def imageinfo(title):
        number = int(title.rsplit("-", 1)[-1].removesuffix(".jpg").removeprefix("File:") or 0)
        return {
            "title": title,
            "imageinfo": [
                {
                    "thumburl": f"https://example.test/{(64, 80, 96)[number % 3]}.jpg",
                    "extmetadata": {
                        "Artist": {"value": '<a href="x">Ann Author</a>'},
                        "LicenseShortName": {"value": "CC BY 4.0"},
                    },
                }
            ],
        }

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    def urlopen(request):
        url = request.full_url
        assert url.startswith(("https://commons.wikimedia.org/", "https://example.test/"))
        if url.startswith("https://example.test/"):
            return Response(photo(int(url.rsplit("/", 1)[-1].removesuffix(".jpg"))))
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        if query.get("list") == ["categorymembers"]:  # titles of a category, six photos each
            category = query["cmtitle"][0].removeprefix("Category:")
            members = [{"title": f"File:{category}-{n}.jpg"} for n in range(6)]
            return Response(json.dumps({"query": {"categorymembers": members}}).encode())
        if "titles" in query:  # the details of the chosen photos
            pages = {str(n): imageinfo(title) for n, title in enumerate(query["titles"][0].split("|"))}
            return Response(json.dumps({"query": {"pages": pages}}).encode())
        pages = {"1": imageinfo("File:Example-0.jpg")}  # a category listing with details, for the ONNX notebook
        return Response(json.dumps({"query": {"pages": pages}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)


def install_fakes(monkeypatch):
    """Replace the models and the browser with examples; return what they recorded."""
    instances = []
    tokenizers = []
    prompts = []
    chats = []
    hub_tags = {}  # model -> Hub pipeline tag; unlisted models are text generation
    hosted_checks = []

    class ExampleLLM:
        def __init__(self, config):
            self.config = config
            self.disposed = False
            self.js = types.SimpleNamespace(backend=config.get("backend"))  # the BrowserRuntime handle
            instances.append(self)

        @classmethod
        async def create(cls, **config):
            assert all(instance.disposed for instance in instances), "Dispose previous instances before loading another"
            return cls(config)

        async def generate(self, prompt):
            assert not self.disposed and self.config.get("generator_model")
            prompts.append(prompt)
            completion = " Example completion."
            return prompt + completion if self.config.get("return_full_text", True) else completion

        async def chat(self, messages):
            assert not self.disposed and self.config.get("generator_model")
            chats.append(messages)
            return "Example completion."

        async def chat_stream(self, messages):
            self.streaming = True
            try:
                for chunk in (await self.chat(messages)).split(" "):
                    if not self.streaming:
                        return
                    yield chunk + " "
                    await asyncio.sleep(0)
            finally:
                self.streaming = False

        async def chat_tokens(self, messages, alternatives=1):
            async for chunk in self.chat_stream(messages):
                yield {"text": chunk, "prob": 0.6, "alternatives": [{"text": " alt", "prob": 0.3}][:alternatives]}

        async def cancel(self):
            running, self.streaming = getattr(self, "streaming", False), False
            return running

        async def embed(self, text):
            assert not self.disposed and self.config.get("embedding_model")
            return [1.0, 0.0]

        async def similarity_search(self, query, docs, k=None):
            await self.embed(query)
            return [(doc, 0.9) for doc in docs[:k]]

        async def classify(self, text, top_k=None):
            assert not self.disposed and self.config.get("classification_model")
            return [{"label": "POSITIVE", "score": 0.9}][:top_k]

        @classmethod
        async def model_task(cls, model):
            return hub_tags.get(model, "text-generation")

        @classmethod
        async def model_info(cls, model, task=None, backend="wasm", dtype=None):
            task = task or await cls.model_task(model)
            files = [
                {"name": "config.json", "size": 10, "cached": False},
                {"name": "onnx/model.onnx", "size": None, "cached": False},
            ]
            return ModelInfo(model, "main", task, backend, dtype, "partial", None, files)

        @classmethod
        async def hosted_base(cls, model_id, *, hosted_models_url=None):
            hosted_checks.append(model_id)
            return None

        @classmethod
        async def pipeline(cls, task, model, **options):
            assert task in SUPPORTED_TASKS and model
            return await cls.create(task=task, task_model=model, **options)

        async def __call__(self, inputs, **kwargs):
            assert not self.disposed and self.config.get("task_model")
            task = self.config["task"]
            if task == "zero-shot-classification":
                labels = kwargs["candidate_labels"]
                return {"sequence": inputs, "labels": labels, "scores": [1 / len(labels)] * len(labels)}
            if task == "translation":
                if isinstance(inputs, str):
                    return {"translation_text": "Exemple."}
                return [{"translation_text": "Exemple."} for _ in inputs]
            if task == "image-classification":
                return [{"label": "tiger", "score": 0.9}, {"label": "cat", "score": 0.1}][: kwargs.get("top_k", 2)]
            if task == "zero-shot-image-classification":
                return [
                    {"label": label, "score": 1 / len(kwargs["candidate_labels"])}
                    for label in kwargs["candidate_labels"]
                ]
            if task == "image-feature-extraction":
                return [[1.0, 0.0], [0.6, 0.8]] if isinstance(inputs, list) else [1.0, 0.0]
            if task == "object-detection":
                if isinstance(inputs, bytes):  # a photo from the fake Commons: 64 px wide has objects, 80 none
                    import io

                    from PIL import Image

                    width = Image.open(io.BytesIO(inputs)).width
                    if width == 96:
                        raise RuntimeError("could not be decoded")
                    if width == 80:
                        return []
                return [
                    {"label": "cat", "score": 0.99, "box": {"xmin": 1.2, "ymin": 2.0, "xmax": 30.5, "ymax": 40.0}},
                    {"label": "cat", "score": 0.8, "box": {"xmin": 0.0, "ymin": 0.0, "xmax": 10.0, "ymax": 12.0}},
                ]
            if task in ("background-removal", "image-to-image"):
                return _png(612 * (2 if task == "image-to-image" else 1), 408)
            if task == "depth-estimation":
                return {"depth": _png(612, 408), "predicted_depth": [[0.0, 0.5], [1.0, 1.5]]}
            if task == "image-segmentation":
                return [
                    {"label": "cat", "score": 0.9, "mask": _png(612, 408)},
                    {"label": "sky", "score": None, "mask": _png(612, 408)},
                ]
            if task == "audio-classification":
                return [{"label": "Violin", "score": 0.4}, {"label": "flute", "score": 0.2}][: kwargs.get("top_k", 2)]
            if task == "text-to-speech":
                from lmlite import Speech

                return Speech([0.0, 0.25, -0.25] * 1600, 16000)
            return {"text": "Example transcript."}

        async def map(self, inputs, *, progress_callback=None, on_error="raise", **kwargs):
            results = []
            for done, item in enumerate(inputs, 1):
                try:
                    results.append(await self(item, **kwargs))
                except Exception as exc:
                    if on_error == "raise":
                        raise
                    results.append(exc)
                if progress_callback:
                    progress_callback(done, len(inputs))
            return results

        async def export_models(self):
            assert not self.disposed

        async def dispose(self):
            self.disposed = True

        @classmethod
        async def tokenizer(cls, model=None, **options):
            tokenizer = ExampleTokenizer(model)
            tokenizers.append(tokenizer)
            return tokenizer

    class ExampleTokenizer:
        vocab_size = 100

        def __init__(self, model):
            self.model = model
            self.closed = False

        def encode(self, text, *, add_special_tokens=False):
            assert not self.closed and isinstance(text, str)
            return (
                [0, *range(1, len(text.split()) + 1), 0]
                if add_special_tokens
                else list(range(1, len(text.split()) + 1))
            )

        def decode(self, ids):
            assert not self.closed
            return " ".join(f"t{i}" for i in ids)

        def close(self):
            self.closed = True

    class ExampleEmbedder(ExampleLLM):
        @classmethod
        async def create(cls, model, *, backend=None, dtype=None, **options):
            config = {"embedding_model": model, "embedding_backend": backend, "embedding_dtype": dtype, **options}
            return cls(config)  # an embedder is loaded next to a generator in the demo and the retrieval notebook

    class ExampleClassifier(ExampleLLM):
        @classmethod
        async def create(cls, model, *, backend="wasm", dtype=None, **options):
            return cls({"classification_model": model, "backend": backend, "dtype": dtype, **options})

    monkeypatch.setattr("lmlite.TextGenerator", ExampleLLM)
    monkeypatch.setattr("lmlite.Embedder", ExampleEmbedder)
    monkeypatch.setattr("lmlite.Classifier", ExampleClassifier)
    for name in ("pipeline", "tokenizer", "model_info", "model_task", "hosted_base"):
        if hasattr(ExampleLLM, name):
            monkeypatch.setattr(f"lmlite.{name}", getattr(ExampleLLM, name))
    monkeypatch.setattr("lmlite.clear_cache", AsyncMock(return_value={"deleted_caches": [], "deleted_databases": []}))
    monkeypatch.setattr(
        "lmlite.cached_models",
        AsyncMock(
            return_value=[
                {
                    "model_id": "Xenova/distilgpt2",
                    "revision": "main",
                    "model_type": "gpt2",
                    "task": "text-generation",
                    "files": ["config.json", "onnx/model.onnx"],
                    "file_sizes": {"config.json": 1_000_000, "onnx/model.onnx": None},
                    "size": 1_000_000,
                },
                {
                    "model_id": None,
                    "revision": None,
                    "model_type": None,
                    "task": None,
                    "files": ["other.bin"],
                    "file_sizes": {"other.bin": None},
                    "size": None,
                },
            ]
        ),
        raising=False,
    )
    # The cache manager widget imports these from the modules, not from the lmlite package.
    monkeypatch.setattr("lmlite.widgets.Session", ExampleLLM)
    monkeypatch.setattr("lmlite.widgets.model_task", ExampleLLM.model_task)
    monkeypatch.setattr("lmlite.widgets.pipeline", ExampleLLM.pipeline)
    for name in ("cached_models", "clear_cache"):
        monkeypatch.setattr(f"lmlite.widgets.{name}", getattr(sys.modules["lmlite"], name))
    installer = types.ModuleType("install")
    installer._ = AsyncMock()
    monkeypatch.setitem(sys.modules, "install", installer)
    browser = types.ModuleType("js")

    def js_eval(source):
        # The GPU notebook's JavaScript probes: the adapter, then per-backend tensor locations.
        if "shader-f16" in source:  # the text-to-image notebook also needs float16 shaders and big buffers
            return AsyncMock(
                return_value='{"vendor": "example", "fallback": false, "shader_f16": true, "max_buffer_bytes": 4294967292}'
            )
        if "requestAdapter" in source:
            return AsyncMock(return_value='{"vendor": "example", "fallback": false}')
        if "performance.memory" in source:
            return AsyncMock(return_value='{"used_mb": 1900, "limit_mb": 3760}')
        return AsyncMock(
            side_effect=lambda llm: '{"cpu": 1, "gpu-buffer": 2}' if llm.backend == "webgpu" else '{"cpu": 3}'
        )

    browser.eval = js_eval
    monkeypatch.setitem(sys.modules, "js", browser)
    return types.SimpleNamespace(
        instances=instances,
        tokenizers=tokenizers,
        prompts=prompts,
        chats=chats,
        hosted_checks=hosted_checks,
        llm=ExampleLLM,
    )
