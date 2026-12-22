# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""ch23_gemini-nano in the real JupyterLab UI of the xeus-python site, with a fake LanguageModel on the page only.

The kernel runs in a Web Worker that has no LanguageModel, as in Chrome, so this checks that the calls cross to the page
through the widget (#263). The real model is not used: a real Chrome with the model downloaded is a manual check."""

import pytest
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
