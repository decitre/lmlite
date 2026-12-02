# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""The playground as a Hugging Face Static Space, served from the folder `scripts/make-playground-space.sh` writes, with
the headers its README.md asks for. Opt-in beyond `-m browser`: it needs the two Lab sites, built without bundled models:

    LITE_SITES="xeus pyodide" bash scripts/lite-build.sh

then `pixi run playground-smoke`. For each kernel (xeus-python and Pyodide) it opens a notebook in the real JupyterLab UI
under those headers, checks that the page is cross-origin isolated, and runs the tokenizers notebook (a package import,
downloads from the Hub, and the kernel's worker). Whether Hugging Face sends the headers, and the Space page that embeds
the app in a frame, need a real Space.
"""

import functools
import http.server
import subprocess
import threading
from pathlib import Path

import lab
import pytest
from playwright.sync_api import sync_playwright
from test_space import front_matter

pytestmark = pytest.mark.browser

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "workspace/public"


@pytest.fixture(scope="module")
def playground(tmp_path_factory):
    if not all((PUBLIC / site / "lab/index.html").is_file() for site in ("xeus", "pyodide")):
        pytest.skip('no built Lab sites: run `LITE_SITES="xeus pyodide" bash scripts/lite-build.sh`')
    folder = tmp_path_factory.mktemp("playground") / "space"
    done = subprocess.run(
        ["bash", str(ROOT / "scripts/make-playground-space.sh"), str(folder)], capture_output=True, text=True
    )
    if done.returncode:
        pytest.skip(done.stderr.strip())  # a site with bundled models
    values, headers = front_matter(folder / "README.md")

    class Handler(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            for name, value in headers.items():
                self.send_header(name, value)
            super().end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", values, headers, folder
    server.shutdown()
    server.server_close()


def test_the_space_is_set_up_for_the_playground(playground):
    _, values, headers, folder = playground
    # A Static Space serves relative to the directory of app_file, so the entry file is at the top of the folder.
    assert values["sdk"] == "static" and values["app_file"] == "index.html"
    assert headers == {
        "cross-origin-embedder-policy": "require-corp",
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "cross-origin",
    }
    entry = (folder / values["app_file"]).read_text()
    assert "url=xeus/lab/index.html?path=ch01_demo.ipynb" in entry and "pyodide/lab/index.html" in entry
    assert not (folder / "xeus/files/models").exists() and not (folder / "pyodide/files/models").exists()
    assert len((folder / "REVISION").read_text().split()[0]) == 40  # the commit it was built from


@pytest.mark.parametrize("kernel", ["xeus", "pyodide"])
def test_a_notebook_runs_in_lab_cross_origin_isolated(playground, kernel):
    base, _, _, _ = playground
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        try:
            page = browser.new_context(viewport={"width": 1400, "height": 1000}).new_page()
            page.set_default_timeout(lab.TIMEOUT)
            page.on("console", lambda message: lab.console.append(f"{message.type}: {message.text[:200]}"))
            page.on("pageerror", lambda error: lab.console.append(f"pageerror: {str(error)[:200]}"))
            lab.console.clear()
            lab.open_notebook(page, f"{base}/{kernel}", "ch18_tokenizers.ipynb")
            isolated = page.evaluate("self.crossOriginIsolated")
            lab.run_all(page)
            lab.wait_for_all_cells(page)
            shown = lab.outputs(page)
        finally:
            browser.close()

    assert isolated is True  # without it, WebAssembly cannot use threads
    assert shown["errors"] == []
    assert "gpt2: vocabulary of" in "".join(shown["text"])
