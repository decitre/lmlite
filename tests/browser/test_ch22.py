# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""ch22_multimodal-agent in the real JupyterLab UI: ask by voice, get an answer, cancel (needs network, ~1 GB of models)."""

import lab
import pytest
from test_lab_notebooks import BROWSERS, FAKE_MICROPHONE, in_lab

pytestmark = pytest.mark.browser

QUESTION = "Ask your question, then tap Stop (Cancel to finish)"


@pytest.mark.parametrize("browser_name", BROWSERS)
def test_agent_notebook_answers_a_recorded_question_and_cancels(xeus_site, browser_name):
    def ask_then_cancel(page):
        lab.run_all(page)
        page.get_by_text(QUESTION, exact=True).wait_for()  # the models are loaded
        lab.tap(page, QUESTION, 1)  # Record
        stop = page.get_by_role("button", name="Stop", exact=True)
        stop.wait_for()
        page.wait_for_timeout(2000)
        stop.click()
        page.wait_for_function(  # in an output, not in the source of the cell that prints it
            "[...document.querySelectorAll('.jp-OutputArea')].some(e => e.innerText.includes('Assistant:'))"
        )
        page.get_by_text(QUESTION, exact=True).wait_for()  # the next round
        lab.tap(page, QUESTION, 2)  # Cancel

    shown = in_lab(
        xeus_site,
        "ch22_multimodal-agent.ipynb",
        ask_then_cancel,
        FAKE_MICROPHONE,
        ["microphone", "camera"],
        browser_name,
    )

    text = "".join(shown["text"])
    errors = [error for error in shown["errors"] if "mms-tts" not in error]  # the optional speech cell may fail
    assert errors == [], f"{errors}\n{text[-3000:]}"
    assert "You:" in text and "Assistant:" in text, text[-3000:]
