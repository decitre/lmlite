# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""What the Voici apps show and ask for when the library moved a pipeline from WebGPU to WASM (it retries a run that
fails or returns nothing), with each app's cell run against a fake pipeline."""

import ast
import inspect
import io
import json
import sys
import types
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

import lmlite

APPS = Path(__file__).resolve().parents[1] / "apps"


class FakePipeline:
    """A pipeline that, like the library, moves itself to WASM when its WebGPU run fails or comes back empty."""

    def __init__(self, backend, result, falls_back, fails_on):
        self.llm = types.SimpleNamespace(backend=backend, backend_fallback_reason=None)
        self.result, self.falls_back, self.fails_on = result, falls_back, fails_on
        self.calls = []
        self.dispose = AsyncMock()

    async def __call__(self, value, **options):
        self.calls.append(options)
        if self.llm.backend == "webgpu" and self.falls_back:
            self.llm.backend = "wasm"
            self.llm.backend_fallback_reason = "failed to call OrtRun(): shader"
        if self.llm.backend in self.fails_on:
            raise RuntimeError("out of memory")
        return self.result


async def run_app(monkeypatch, name, result, falls_back=True, fails_on=()):
    """Run the app's cell with a fake `pipeline`, and return its namespace, the backends the app asked for and the
    pipelines it got."""
    asked = []
    pipes = []

    async def pipeline(task, model, backend, quiet, image_size=None):
        asked.append(backend)
        pipes.append(FakePipeline(backend, result, falls_back, fails_on))
        return pipes[-1]

    monkeypatch.setattr(lmlite, "pipeline", pipeline)
    monkeypatch.setitem(sys.modules, "js", types.SimpleNamespace(eval=MagicMock()))
    cells = json.loads((APPS / f"{name}.ipynb").read_text())["cells"]
    source = "".join(next(c for c in cells if c["cell_type"] == "code")["source"])
    namespace = {}
    code = compile(source, name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    done = eval(code, namespace)  # noqa: S307 - the notebook's own cell
    if inspect.isawaitable(done):
        await done
    return namespace, asked, pipes


def photo():
    from PIL import Image

    jpeg = io.BytesIO()
    Image.new("RGB", (64, 48)).save(jpeg, format="JPEG")
    return jpeg.getvalue()


CAT = [{"label": "cat", "score": 0.9, "box": {"xmin": 1, "ymin": 5, "xmax": 20, "ymax": 30}}]


async def test_the_camera_app_says_when_the_library_moved_the_detector_to_wasm(monkeypatch):
    namespace, asked, pipes = await run_app(monkeypatch, "camera-objects", CAT)

    await namespace["detect"](photo())

    assert asked == ["webgpu"]  # the app does not load a second model: the library did the retry
    assert namespace["status"].value.startswith("Found: cat 0.90 (wasm after webgpu failed, ")
    assert pipes[0].calls == [{"threshold": 0.05}]  # the weak candidates are what tells the library nothing came back


async def test_the_camera_app_shows_the_backend_when_nothing_went_wrong(monkeypatch):
    namespace, asked, _ = await run_app(monkeypatch, "camera-objects", CAT, falls_back=False)

    await namespace["detect"](photo())

    assert namespace["status"].value.startswith("Found: cat 0.90 (webgpu, ")


async def test_the_translator_app_keeps_wasm_after_the_library_moved_a_step_there(monkeypatch):
    namespace, asked, pipes = await run_app(monkeypatch, "speak-french", {"text": "hi"})

    assert await namespace["run"]("automatic-speech-recognition", "whisper-tiny.en", b"wav") == {"text": "hi"}
    assert await namespace["run"]("translation", "opus-mt-en-fr", "hi") == {"text": "hi"}

    assert asked == ["webgpu", "wasm"]  # the second model goes straight to WASM
    assert namespace["timings"][0].startswith("whisper-tiny.en on wasm: ")
    assert "whisper-tiny.en on wasm (fell back from webgpu: failed to call OrtRun()" in namespace["notes"][0]
    assert all(pipe.dispose.await_count == 1 for pipe in pipes)  # one model at a time, each released


async def test_a_failure_is_shown_and_the_model_still_released(monkeypatch):
    namespace, asked, pipes = await run_app(
        monkeypatch, "speak-french", {"text": "hi"}, falls_back=False, fails_on=("webgpu",)
    )

    with pytest.raises(RuntimeError, match="out of memory"):
        await namespace["run"]("translation", "opus-mt-en-fr", "hi")

    assert asked == ["webgpu"]  # no retry in the app
    assert namespace["timings"] == ["opus-mt-en-fr on webgpu: failed"]
    pipes[0].dispose.assert_awaited_once()
