# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Opt-in browser check of the WebGPU to WASM fallback (it downloads a small model from the Hub). Headless Chromium
without --enable-unsafe-webgpu has no WebGPU adapter."""

import os
import shlex
import sys

import pytest
from kernels import run_in_pyodide, run_in_xeus

pytestmark = pytest.mark.browser

KERNEL_CODE = r"""
import json
import js
from lmlite import Classifier

MODEL = "Xenova/distilbert-base-uncased-finetuned-sst-2-english"
has_adapter = bool(await js.eval("(async () => Boolean(await navigator.gpu?.requestAdapter()))()"))

fallen_back = await Classifier.create(MODEL, backend="webgpu")
backend = fallen_back.backend
label = (await fallen_back.classify("I love this"))[0]["label"]
await fallen_back.dispose()

try:
    pinned = await Classifier.create(MODEL, backend="webgpu", backend_fallback=False)
    pinned_error = None
    await pinned.dispose()
except Exception as error:
    pinned_error = str(error)

print("RESULT" + json.dumps({"has_adapter": has_adapter, "backend": backend, "label": label, "pinned_error": pinned_error}))
"""


def test_webgpu_falls_back_to_wasm_without_an_adapter_and_can_be_pinned(source_server):
    result = run_in_pyodide(source_server, KERNEL_CODE, packages=("tqdm",))  # no WebGPU flags
    assert not result["has_adapter"], "this check needs a browser without WebGPU"
    assert result["backend"] == "wasm" and result["label"] == "POSITIVE"
    assert result["pinned_error"] and "webgpu" in result["pinned_error"].lower()


# A WebGPU run that fails (a shader the browser cannot compile, as in Firefox on macOS) must not break a WASM load that
# comes after it in the same page. (backend_fallback=False: the library would retry the failed run on WASM itself.) Needs a browser with a WebGPU adapter: LMLITE_WEBGPU_ARGS picks the flags.
GPU_ARGS = shlex.split(
    os.getenv(
        "LMLITE_WEBGPU_ARGS",
        "--enable-unsafe-webgpu --enable-gpu --ignore-gpu-blocklist"
        + (" --use-angle=metal" if sys.platform == "darwin" else ""),
    )
)
IMAGE = "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikxMC4pLSwzOko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//2wBDAQ4ODhMREyYVFSZPNS01T09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0//wAARCAAYACADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwC/RRRXecQUUUUAFFFFABRRRQB//9k="  # a 32 x 24 JPEG
# Makes every WebGPU compute pipeline fail to compile while globalThis.__failGpu is true, as in Firefox on macOS.
SIMULATE_GPU_FAILURE = r"""
js.eval('''(() => { for (const name of ['createComputePipeline', 'createComputePipelineAsync']) {
  const original = GPUDevice.prototype[name];
  GPUDevice.prototype[name] = function (...args) {
    if (globalThis.__failGpu) throw new Error('simulated WebGPU failure: no matching function for call to set_output_by_indices');
    return original.apply(this, args);
  };
} globalThis.__failGpu = true; })()''')
"""
# dtype="q8" in both kernels: since #195 a task on WebGPU loads fp32 first, which compiles its shaders at load, so the
# simulated failure would surface in pipeline() and not in the run these tests are about.
KERNEL_RUN_FAILURE = (
    r"""
import base64, json, js
from lmlite import pipeline

has_adapter = bool(await js.eval("(async () => Boolean(await navigator.gpu?.requestAdapter()))()"))
__SIMULATE__
image = base64.b64decode("%s")
out = {"has_adapter": has_adapter}
for label, backend in (("webgpu", "webgpu"), ("wasm_after", "wasm")):
    detector = await pipeline("object-detection", model="detr-resnet-50", backend=backend, dtype="q8", backend_fallback=False, quiet=True)
    try:
        await detector(image, threshold=0.6)
        out[label] = "ok"
    except Exception as error:
        out[label] = "ERR " + str(error)[:200]
    await detector.dispose()
print("RESULT" + json.dumps(out))
""".replace("__SIMULATE__", SIMULATE_GPU_FAILURE)
    % IMAGE
)


def test_a_wasm_load_after_a_failed_webgpu_run_works_in_xeus(xeus_site):
    result = run_in_xeus(xeus_site, KERNEL_RUN_FAILURE, args=GPU_ARGS)
    if not result["has_adapter"]:
        pytest.skip("this browser has no WebGPU adapter: set LMLITE_WEBGPU_ARGS")
    assert result["webgpu"].startswith("ERR") and "simulated WebGPU failure" in result["webgpu"]
    assert (
        result["wasm_after"] == "ok"
    )  # it failed with the same error before lmlite.js imported a fresh Transformers.js


KERNEL_LIBRARY_RETRY = (
    r"""
import base64, json, js
from lmlite import pipeline

has_adapter = bool(await js.eval("(async () => Boolean(await navigator.gpu?.requestAdapter()))()"))
__SIMULATE__
image = base64.b64decode("%s")
detector = await pipeline("object-detection", model="detr-resnet-50", backend="webgpu", dtype="q8", quiet=True)
loaded_on = detector.llm.backend
detections = await detector(image, threshold=0.05)  # one call: the library retries on WASM itself
out = {
    "has_adapter": has_adapter,
    "loaded_on": loaded_on,
    "backend": detector.llm.backend,
    "reason": detector.llm.backend_fallback_reason,
    "detections": len(detections),
}
await detector.dispose()
print("RESULT" + json.dumps(out))
""".replace("__SIMULATE__", SIMULATE_GPU_FAILURE)
    % IMAGE
)


def test_the_library_retries_a_failed_webgpu_run_on_wasm_in_xeus(xeus_site):
    result = run_in_xeus(xeus_site, KERNEL_LIBRARY_RETRY, args=GPU_ARGS)
    if not result["has_adapter"]:
        pytest.skip("this browser has no WebGPU adapter: set LMLITE_WEBGPU_ARGS")
    assert result["loaded_on"] == "webgpu"  # the load worked: it is the run that fails
    assert result["backend"] == "wasm" and "simulated WebGPU failure" in result["reason"]
    # the call returned with no error for the caller (a 32 x 24 image has nothing to detect: the count is not checked)


# The same two kernels in Pyodide on the plain source server, which has no site build, so Transformers.js comes from
# jsDelivr: the fresh import must isolate a failed WebGPU run there too (#172).
def test_a_wasm_load_after_a_failed_webgpu_run_works_from_jsdelivr(source_server):
    result = run_in_pyodide(source_server, KERNEL_RUN_FAILURE, args=GPU_ARGS)
    if not result["has_adapter"]:
        pytest.skip("this browser has no WebGPU adapter: set LMLITE_WEBGPU_ARGS")
    assert result["webgpu"].startswith("ERR") and "simulated WebGPU failure" in result["webgpu"]
    assert result["wasm_after"] == "ok"


def test_the_library_retries_a_failed_webgpu_run_on_wasm_from_jsdelivr(source_server):
    result = run_in_pyodide(source_server, KERNEL_LIBRARY_RETRY, args=GPU_ARGS)
    if not result["has_adapter"]:
        pytest.skip("this browser has no WebGPU adapter: set LMLITE_WEBGPU_ARGS")
    assert result["loaded_on"] == "webgpu"
    assert result["backend"] == "wasm" and "simulated WebGPU failure" in result["reason"]
