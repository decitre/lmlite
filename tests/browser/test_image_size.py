# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Opt-in browser check of `pipeline(..., image_size=...)` with the real DETR (a download of 43 MB, a few runs on WASM).

DETR resizes the shorter side of a photo to 800 px, which scales a 640 x 480 camera photo up. At 480 it should find the
same objects in a fraction of the time (about a fifth on an Apple M-series Mac, #126); the test only asks for less than
70% of the time, so that a loaded machine does not fail it.
"""

import pytest
from kernels import run_in_pyodide

pytestmark = pytest.mark.browser

CATS_URL = "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/cats.jpg"
KERNEL_CODE = r"""
import json, time
from lmlite import pipeline

async def measure(**options):
    detector = await pipeline("object-detection", model="Xenova/detr-resnet-50", backend="wasm", quiet=True, **options)
    await detector("%s", threshold=0.9)  # the first run includes the setup
    start = time.perf_counter()
    found = await detector("%s", threshold=0.9)
    seconds = time.perf_counter() - start
    await detector.dispose()
    return seconds, sorted({item["label"] for item in found})

default_seconds, default_labels = await measure()
small_seconds, small_labels = await measure(image_size=480)
print("RESULT" + json.dumps({"default": default_seconds, "small": small_seconds, "default_labels": default_labels, "small_labels": small_labels}))
""" % (CATS_URL, CATS_URL)


def test_image_size_480_is_faster_with_the_same_objects(source_server):
    result = run_in_pyodide(source_server, KERNEL_CODE, packages=("tqdm",))
    assert "cat" in result["default_labels"] and result["small_labels"] == result["default_labels"]
    assert result["small"] < 0.7 * result["default"], result
