# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""The camera app as a Hugging Face Static Space, served from the folder `scripts/make-space.sh` writes, with the headers
its README.md asks for. Opt-in beyond `-m browser`: it needs the site built with the camera app only (the speech app's
voice is non-commercial and must not be in a Space):

    VOICI_APPS=camera-objects LITE_SITES=voici bash scripts/lite-build.sh

then `pixi run space-smoke`. It checks what can be checked without an account: the page is cross-origin isolated under
those headers, the app still loads its kernel and model and finds the objects, and the speech app is not in the folder.
Whether Hugging Face sends the headers, and the camera inside its embedded frame, need a real Space.
"""

import functools
import http.server
import subprocess
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from playwright.sync_api import sync_playwright

pytestmark = pytest.mark.browser

ROOT = Path(__file__).resolve().parents[2]
CATS_URL = "https://huggingface.co/datasets/Xenova/transformers.js-docs/resolve/main/cats.jpg"
FAKE_DEVICES = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]


def front_matter(readme):
    """The scalar keys and the `custom_headers` of the README's YAML front matter (a small subset of YAML)."""
    lines = readme.read_text().split("---")[1].strip().splitlines()
    values, headers = {}, {}
    for line in lines:
        if line.startswith("  ") and ":" in line:
            key, value = line.strip().split(":", 1)
            headers[key.strip()] = value.strip()
        elif ":" in line:
            key, value = line.split(":", 1)
            values[key.strip()] = value.strip()
    return values, headers


@pytest.fixture(scope="module")
def space(tmp_path_factory):
    if not (ROOT / "workspace/public/apps/voici/render/camera-objects.html").is_file():
        pytest.skip("no built apps site: run `VOICI_APPS=camera-objects LITE_SITES=voici bash scripts/lite-build.sh`")
    folder = tmp_path_factory.mktemp("space") / "space"
    done = subprocess.run(["bash", str(ROOT / "scripts/make-space.sh"), str(folder)], capture_output=True, text=True)
    if done.returncode:
        pytest.skip(done.stderr.strip())  # the site has the speech app, or none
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
    yield f"http://127.0.0.1:{server.server_port}", values, headers
    server.shutdown()
    server.server_close()


def test_the_space_sets_up_isolation_and_leaves_out_the_speech_app(space):
    base, values, headers = space
    # A Static Space serves relative to the directory of app_file: a nested one made every other file a 404 (the pilot).
    assert values["sdk"] == "static" and values["app_file"] == "camera-objects.html"
    # The CORP header too: the Space page on huggingface.co is itself isolated, and it refuses to embed a document that
    # does not send it (a blank app in Chromium and Firefox on the first upload).
    assert headers == {
        "cross-origin-embedder-policy": "require-corp",
        "cross-origin-opener-policy": "same-origin",
        "cross-origin-resource-policy": "cross-origin",
    }
    entry = urllib.request.urlopen(f"{base}/{values['app_file']}").read().decode()
    assert "url=voici/render/camera-objects.html" in entry  # it takes the visitor to the app
    with pytest.raises(urllib.error.HTTPError, match="404"):
        urllib.request.urlopen(f"{base}/voici/render/speak-french.html")


def test_the_camera_app_runs_cross_origin_isolated(space, tmp_path):
    base, _, _ = space
    cats = tmp_path / "cats.mjpeg"
    cats.write_bytes(urllib.request.urlopen(CATS_URL).read())
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=[*FAKE_DEVICES, f"--use-file-for-fake-video-capture={cats}"])
        context = browser.new_context(viewport={"width": 700, "height": 900})
        context.grant_permissions(["camera"])
        page = context.new_page()
        page.set_default_timeout(480000)
        try:
            page.goto(f"{base}/voici/render/camera-objects.html", wait_until="domcontentloaded")
            isolated = page.evaluate("self.crossOriginIsolated")
            page.wait_for_function(
                "[...document.querySelectorAll('button')].some(b => b.textContent.trim() === 'Take a shot' && !b.disabled)"
            )
            page.get_by_label("Debug").check()
            page.get_by_role("button", name="Take a shot", exact=True).click()
            page.get_by_role("button", name="Retry", exact=True).wait_for()
            text = page.inner_text("body")
        finally:
            browser.close()

    assert isolated is True  # without it, WebAssembly cannot use threads
    assert "cat 1.00" in text and "couch" in text  # the objects, from the photo of the two cats
    assert "isolated: True, cores: " in text  # the Debug box says so too, for a phone where there is no console
