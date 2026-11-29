# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""The Voici apps' swap from WebGPU to WASM, with the cell run against a pipeline whose WebGPU run fails."""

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
    def __init__(self, backend, result, fails_on, empty=None, empty_on=()):
        self.llm = types.SimpleNamespace(backend=backend, backend_fallback_reason=None)
        self.result, self.fails_on, self.empty, self.empty_on = result, fails_on, empty, empty_on
        self.dispose = AsyncMock()

    async def __call__(self, value, **options):
        if self.llm.backend in self.fails_on:
            raise RuntimeError("failed to call OrtRun(): shader")
        return self.empty if self.llm.backend in self.empty_on else self.result


async def run_app(monkeypatch, name, result, fails_on=("webgpu",), empty=None, empty_on=()):
    """Run the app's cell with a fake `pipeline`, and return its namespace and the backends the app asked for."""
    asked = []
    sizes = []

    async def pipeline(task, model, backend, quiet, image_size=None):
        asked.append(backend)
        sizes.append(image_size)
        return FakePipeline(backend, result, fails_on, empty, empty_on)

    monkeypatch.setattr(lmlite, "pipeline", pipeline)
    monkeypatch.setitem(sys.modules, "js", types.SimpleNamespace(eval=MagicMock()))
    cells = json.loads((APPS / f"{name}.ipynb").read_text())["cells"]
    source = "".join(next(c for c in cells if c["cell_type"] == "code")["source"])
    namespace = {}
    code = compile(source, name, "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    done = eval(code, namespace)  # noqa: S307 - the notebook's own cell
    if inspect.isawaitable(done):
        await done
    namespace["asked_sizes"] = sizes  # what each load asked for as image_size
    return namespace, asked


async def test_the_camera_app_retries_a_failed_webgpu_run_on_wasm_and_says_so(monkeypatch):
    from PIL import Image

    namespace, asked = await run_app(
        monkeypatch,
        "camera-objects",
        [{"label": "cat", "score": 0.9, "box": {"xmin": 1, "ymin": 5, "xmax": 20, "ymax": 30}}],
    )
    jpeg = io.BytesIO()
    Image.new("RGB", (64, 48)).save(jpeg, format="JPEG")

    await namespace["detect"](jpeg.getvalue())

    assert asked == ["webgpu", "wasm"]
    assert namespace["status"].value.startswith("Found: cat 0.90 (wasm after webgpu failed, ")
    assert namespace["swapped"] == "failed to call OrtRun(): shader"
    assert namespace["asked_sizes"] == [480, 480]  # DETR's own 800 px would scale a 640 x 480 photo up (#126)
    await namespace["detect"](jpeg.getvalue())  # later photos stay on WASM, with no new retry
    assert asked == ["webgpu", "wasm"]


async def test_the_translator_app_retries_a_failed_webgpu_step_on_wasm_and_keeps_wasm(monkeypatch):
    namespace, asked = await run_app(monkeypatch, "speak-french", {"text": "hi"})

    assert await namespace["run"]("automatic-speech-recognition", "whisper-tiny.en", b"wav") == {"text": "hi"}
    assert await namespace["run"]("translation", "opus-mt-en-fr", "hi") == {"text": "hi"}

    assert asked == ["webgpu", "wasm", "wasm"]  # the second model goes straight to WASM
    assert namespace["timings"][0] == "whisper-tiny.en on webgpu: failed"
    assert namespace["timings"][1].startswith("whisper-tiny.en on wasm: ")
    assert "failed to run, trying wasm: failed to call OrtRun()" in namespace["notes"][1]


async def test_a_wasm_failure_is_not_retried(monkeypatch):
    namespace, asked = await run_app(monkeypatch, "speak-french", {"text": "hi"}, fails_on=("webgpu", "wasm"))

    with pytest.raises(RuntimeError, match="OrtRun"):
        await namespace["run"]("translation", "opus-mt-en-fr", "hi")

    assert asked == ["webgpu", "wasm"]  # one retry, then the error is shown


async def test_the_camera_app_retries_on_wasm_when_webgpu_returns_no_candidates(monkeypatch):
    from PIL import Image

    found = [{"label": "cup", "score": 0.9, "box": {"xmin": 1, "ymin": 5, "xmax": 20, "ymax": 30}}]
    namespace, asked = await run_app(monkeypatch, "camera-objects", found, fails_on=(), empty=[], empty_on=("webgpu",))
    jpeg = io.BytesIO()
    Image.new("RGB", (64, 48)).save(jpeg, format="JPEG")

    await namespace["detect"](jpeg.getvalue())

    assert asked == ["webgpu", "wasm"]
    assert namespace["status"].value.startswith("Found: cup 0.90 (wasm after webgpu failed, ")
    assert namespace["swapped"] == "WebGPU returned no candidates at all"


async def test_the_translator_app_retries_on_wasm_when_webgpu_hears_nothing(monkeypatch):
    namespace, asked = await run_app(
        monkeypatch, "speak-french", {"text": "hi"}, fails_on=(), empty={"text": " "}, empty_on=("webgpu",)
    )

    assert await namespace["run"]("automatic-speech-recognition", "m", b"wav", lambda r: r["text"].strip()) == {
        "text": "hi"
    }
    assert asked == ["webgpu", "wasm"]
    assert "WebGPU gave an empty result" in namespace["notes"][1]
    assert await namespace["run"]("text-to-speech", "t", "hi") == {
        "text": "hi"
    }  # no check: the result is taken as it is
