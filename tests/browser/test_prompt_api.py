# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""ch23_gemini-nano in the real JupyterLab UI of the xeus-python site, with a fake LanguageModel on the page only.

The kernel runs in a Web Worker that has no LanguageModel, as in Chrome, so this checks that the calls cross to the page
through the widget (#263). The real model is not used: a real Chrome with the model downloaded is a manual check."""

import os

import pytest
from kernels import run_in_pyodide
from test_lab_notebooks import in_lab

pytestmark = pytest.mark.browser

FAKE_LANGUAGE_MODEL = """
globalThis.LanguageModel = {
  availability: async () => 'available',
  create: async () => ({
    destroy() {},
    promptStreaming: async function* (messages, { signal }) {
      for (const chunk of ['Embeddings ', 'turn text ', 'into numbers.']) {
        await new Promise((resolve) => setTimeout(resolve, 20));
        if (signal.aborted) throw new DOMException('aborted', 'AbortError');
        yield chunk;
      }
    },
  }),
};
"""


def test_the_notebook_chats_and_streams_through_the_page(xeus_site):
    shown = in_lab(xeus_site, "ch23_gemini-nano.ipynb", init_script=FAKE_LANGUAGE_MODEL)

    text = "".join(shown["text"])
    assert shown["errors"] == [], f"{shown['errors']}\n{text[-3000:]}"
    assert text.count("Embeddings turn text into numbers.") == 2, text  # chat() and chat_stream()


KERNEL_CODE = r"""
import json
from lmlite import TextGenerator

llm = await TextGenerator.create(generator_model="gemini-nano", backend="chrome-prompt-api", quiet=True)
answer = await llm.chat([{"role": "user", "content": "Explain embeddings."}])
chunks = [chunk async for chunk in llm.chat_stream([{"role": "user", "content": "Explain embeddings."}])]
await llm.dispose()
print("RESULT" + json.dumps({"backend": llm.backend, "answer": answer, "streamed": "".join(chunks).strip()}))
"""


def test_a_kernel_on_the_page_uses_the_prompt_api_directly(source_server):
    # Pyodide on the main thread, as the benchmark script runs it: LanguageModel is in its scope, so no widget
    result = run_in_pyodide(source_server, KERNEL_CODE, init_script=FAKE_LANGUAGE_MODEL)
    assert result == {
        "backend": "chrome-prompt-api",
        "answer": "Embeddings turn text into numbers.",
        "streamed": "Embeddings turn text into numbers.",
    }


# The real model, in the installed Chrome, on a profile that has downloaded it (see DEVELOPMENT.md, Generation benchmark).
NANO_PROFILE = os.getenv("LMLITE_NANO_PROFILE")
NANO_ARGS = ["--enable-features=PromptAPIForGeminiNano,OptimizationGuideOnDeviceModel:BypassPerfRequirement"]


@pytest.mark.skipif(not NANO_PROFILE, reason="set LMLITE_NANO_PROFILE to a Chrome profile that has Gemini Nano")
def test_the_notebook_runs_on_real_gemini_nano(xeus_site):
    shown = in_lab(xeus_site, "ch23_gemini-nano.ipynb", args=NANO_ARGS, chrome_profile=NANO_PROFILE)

    text = "".join(shown["text"])
    assert shown["errors"] == [], f"{shown['errors']}\n{text[-3000:]}"
    assert text.lower().count("embedding") >= 2, text  # chat() and chat_stream() each printed an answer about them
