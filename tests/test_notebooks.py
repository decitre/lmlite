# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""Exercise example control flow without downloading models or requiring a browser."""

import ast
import asyncio
import inspect
import json
import random
import re
import sys
import types
from unittest.mock import AsyncMock
from pathlib import Path

import pytest

from notebook_fakes import (
    fake_camera,
    fake_commons,
    fake_diffusion_models,
    fake_microphone,
    fake_onnx_notebook_world,
    install_fakes,
)

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.mark.parametrize("path", sorted(NOTEBOOKS.glob("*.ipynb")), ids=lambda path: path.stem)
async def test_notebooks_run_in_order_and_dispose_models(path, monkeypatch):
    world = install_fakes(monkeypatch)
    instances, tokenizers, prompts, chats, hosted_checks = (
        world.instances,
        world.tokenizers,
        world.prompts,
        world.chats,
        world.hosted_checks,
    )
    ExampleLLM = world.llm
    if path.name == "ch13_vision.ipynb":
        fake_commons(monkeypatch)
        random.seed(0)
    if path.name == "ch17_microphone.ipynb":
        fake_microphone(monkeypatch)
    if path.name == "ch15_camera.ipynb":
        fake_camera(monkeypatch)
    if path.name == "ch06_tool-calling.ipynb":
        replies = iter(['{"tool": "multiply", "arguments": {"a": 17, "b": 23}}', '{"answer": "17 times 23 is 391."}'])

        async def scripted_chat(self, messages):  # the example model replies like a model that follows the protocol
            assert not self.disposed and self.config.get("generator_model")
            chats.append(messages)
            return next(replies)

        monkeypatch.setattr(ExampleLLM, "chat", scripted_chat)

        groups = [
            ("times", "multiply", "compute"),
            ("time", "noon"),
            ("remind", "note", "write"),
            ("joke", "napoleon", "capital", "story"),
            ("dracula", "wrote", "hamlet"),
        ]

        async def keyword_embed(self, text):  # one-hot by keyword group, so the router has something to compare
            assert not self.disposed and self.config.get("embedding_model")
            hits = [sum(word in text.lower() for word in group) for group in groups]
            best = hits.index(max(hits)) if max(hits) else len(groups)
            return [float(i == best) for i in range(len(groups) + 1)]

        monkeypatch.setattr(ExampleLLM, "embed", keyword_embed)

        import io
        import urllib.error
        import urllib.parse
        import urllib.request

        wiki_requests = []

        def fake_wiki(request, timeout):  # en.wikipedia.org answers; any other host cannot be reached
            wiki_requests.append(request.full_url)
            if urllib.parse.urlparse(request.full_url).netloc != "en.wikipedia.org":
                raise urllib.error.URLError("no route to host")
            hit = {"title": "Dracula", "snippet": 'a <span class="searchmatch">novel</span> by Bram Stoker'}
            return io.BytesIO(json.dumps({"query": {"search": [hit]}}).encode())

        monkeypatch.setattr(urllib.request, "urlopen", fake_wiki)
    if path.name == "ch22_multimodal-agent.ipynb":
        fake_microphone(monkeypatch)
        fake_camera(monkeypatch)
        from lmlite.audio import AudioRecorder, CaptureCancelled

        record = AudioRecorder.request  # the fake: a short WAV
        asked = []

        async def one_question(self, prompt, timeout=None, max_seconds=None):
            if prompt.startswith("Ask your question"):
                if asked:  # the second time, the user taps Cancel to finish the loop
                    raise CaptureCancelled("done")
                asked.append(prompt)
            return await record(self, prompt, timeout, max_seconds)

        monkeypatch.setattr(AudioRecorder, "request", one_question)
        replies = iter(['{"tool": "look", "arguments": {}}', '{"answer": "A cat."}'])

        async def scripted_chat(self, messages):  # the model asks for a photo, then answers from what it sees
            chats.append(messages)
            return next(replies)

        async def create(cls, **config):  # the tools load a small model while the language model stays loaded
            return cls(config)

        async def embed(self, text):  # one-hot: see, instrument, anything else (the question, so the model chooses)
            words = text.lower()
            best = (
                0
                if any(w in words for w in ("see", "front", "object", "camera"))
                else (1 if any(w in words for w in ("instrument", "sound", "listen")) else 2)
            )
            return [float(i == best) for i in range(3)]

        monkeypatch.setattr(ExampleLLM, "chat", scripted_chat)
        monkeypatch.setattr(ExampleLLM, "embed", embed)
        monkeypatch.setattr(ExampleLLM, "create", classmethod(create))
    onnx_models = []
    if path.name == "ch19_onnx-models.ipynb":
        onnx_models = fake_onnx_notebook_world(monkeypatch)
    if path.name == "ch20_text-to-image.ipynb":
        onnx_models = fake_diffusion_models(monkeypatch)
    notebook = json.loads(path.read_text())
    namespace = {}
    for cell in notebook["cells"]:
        source = cell["source"]
        if isinstance(source, list):
            source = "".join(source)
        if cell["cell_type"] == "markdown":
            for target in re.findall(r"\]\(([^)]+\.ipynb)\)", source):
                assert (path.parent / target).is_file(), f"Broken notebook link: {target}"
            continue
        code = compile(source, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        result = eval(code, namespace)
        if inspect.isawaitable(result):
            await result
    if path.name == "ch20_text-to-image.ipynb":
        import io

        from PIL import Image

        assert [model.part for model in onnx_models] == ["text_encoder", "unet", "vae_decoder"]
        assert all(model.calls == 1 for model in onnx_models)
        assert Image.open(io.BytesIO(namespace["png"])).size == (512, 512)
        assert set(namespace["seconds"]) == {"text encoder", "unet", "decoder", "total"}
        assert set(namespace["load_seconds"]) == {"text_encoder", "unet", "vae_decoder"}
    if path.name == "ch14_image-outputs.ipynb":
        assert [instance.config["task"] for instance in instances] == [
            "background-removal",
            "depth-estimation",
            "image-segmentation",
            "image-to-image",
        ]
        assert namespace["png_size"](namespace["larger"]) == (1224, 408) and len(namespace["segments"]) == 2
    if path.name == "ch15_camera.ipynb":
        assert [instance.config["task"] for instance in instances] == ["object-detection"]
        assert namespace["photo"].size == (64, 48) and namespace["detections"] and instances[0].disposed
    if path.name == "ch17_microphone.ipynb":
        assert [instance.config["task"] for instance in instances] == [
            "automatic-speech-recognition",
            "audio-classification",
        ]
        assert namespace["wav"][:4] == b"RIFF" and namespace["result"]["text"] == "Example transcript."
    if path.name == "ch16_speech.ipynb":
        assert [instance.config["task"] for instance in instances] == ["text-to-speech"]
        assert namespace["progress"] == ["1/3", "2/3", "3/3"] and len(namespace["clips"]) == 3
        assert namespace["wav"][:4] == b"RIFF" and namespace["speech"].sampling_rate == 16000
    if path.name == "ch19_onnx-models.ipynb":
        assert len(namespace["faces"]) == 1  # the overlapping box was suppressed
        assert namespace["author"] == "Ann Author"
    if path.name == "ch11_orchestration.ipynb":
        panel = namespace["panel"]
        panel.question.value = "<script>alert('test')</script>"
        panel.send.click()
        assert panel.busy and panel.send.disabled and panel.clear.disabled and panel.release.disabled
        task = panel.task
        panel.send.click()
        panel.clear.click()
        panel.release.click()
        assert panel.task is task
        await task
        assert not panel.busy and not panel.send.disabled
        assert "&lt;script&gt;" in panel.transcript.children[0].value
        assert namespace["memory"].get()[-1]["content"] == "Example completion."
        assert "Example completion." in panel.transcript.children[-1].value
        assert panel.stop.disabled

        original_chat = instances[0].chat
        instances[0].chat = AsyncMock(return_value="one two three four five six")
        panel.question.value = "Stop early"
        panel.send.click()
        assert not panel.stop.disabled
        while "Assistant" not in panel.transcript.children[-1].value:
            await asyncio.sleep(0)  # wait for the first streamed chunk
        panel.stop.click()
        await panel.task
        partial = namespace["memory"].get()[-1]["content"]
        assert (
            partial and "one two three four five six".startswith(partial) and partial != "one two three four five six"
        )
        assert panel.status.value.startswith("Stopped") and panel.stop.disabled and not panel.busy
        instances[0].chat = original_chat
        panel.clear.click()
        assert not panel.transcript.children and not namespace["memory"].get()

        original_chat = instances[0].chat
        instances[0].chat = AsyncMock(side_effect=RuntimeError("<failure>"))
        panel.question.value = "Retry this"
        panel.send.click()
        await panel.task
        assert not panel.busy and not panel.send.disabled
        assert not namespace["memory"].get()
        assert "&lt;failure&gt;" in panel.transcript.children[-1].value
        assert panel.question.value == "Retry this"
        instances[0].chat = original_chat

        original_dispose = instances[0].dispose
        instances[0].dispose = AsyncMock(side_effect=RuntimeError("release failed"))
        panel.release.click()
        await panel.task
        assert panel.send.disabled and not panel.release.disabled
        instances[0].dispose = original_dispose
        panel.release.click()
        await panel.task
        assert panel.closed and panel.send.disabled and panel.release.disabled
    if path.name == "ch06_tool-calling.ipynb":
        result, checked, stuck = namespace["result"], namespace["checked"], namespace["stuck"]
        assert (result.stopped, result.answer) == ("answer", "17 times 23 is 391.")
        assert [(step["outcome"], step.get("detail")) for step in result.steps][0] == ("ok", "391")
        assert "multiply" in chats[0][0]["content"] and "391" in chats[1][-1]["content"]
        # invalid replies never run the tool; only the last valid call does
        assert [step["outcome"] for step in checked.steps] == ["invalid", "invalid", "invalid", "ok", "answer"]
        assert namespace["calls"] == [(6, 3)] and checked.answer == "18"
        assert (stuck.stopped, stuck.answer) == ("step_limit", None)
        found, down = namespace["found"], namespace["down"]
        assert (found.steps[0]["tool"], found.steps[0]["detail"]) == ("search_wiki", "Dracula: a novel by Bram Stoker")
        assert found.answer == "Bram Stoker."
        assert (down.steps[0]["outcome"], down.answer) == ("error", "The search failed.")
        assert "no route to host" in down.steps[0]["detail"] and "unreachable.invalid" in down.steps[0]["detail"]
        assert all("Dracula" in url and "origin=%2A" in url for url in wiki_requests)
        assert namespace["routes"] == [
            ("What is 9 times 8?", "multiply"),
            ("Do you know the time?", "current_time"),
            ("Remind me to water the plants", "take_note"),
            ("Tell me a story", None),
        ]
        assert namespace["notes"] == ["Remind me to water the plants"]  # the whole message, saved with no model call
        assert namespace["routed"].steps[0]["tool"] == "multiply" and "router" not in namespace["routed"].steps[0]
        assert (
            namespace["backend"] == "webgpu" and instances[0].config["backend"] == "webgpu"
        )  # the fake has an adapter
    if path.name == "ch22_multimodal-agent.ipynb":
        steps = namespace["result"].steps
        assert namespace["question"] == "Example transcript."
        assert [(step["outcome"], step.get("tool")) for step in steps] == [("ok", "look"), ("answer", None)]
        assert steps[0]["detail"] == "The photo shows: cat."
        assert [i.config.get("task") for i in instances] == [
            None,
            None,
            "automatic-speech-recognition",
            "object-detection",
            "text-to-speech",
        ]
        assert namespace["answer"] == "A cat."
        assert instances[1].config["embedding_model"] == "Xenova/all-MiniLM-L6-v2"
    if path.name == "ch99_model-info.ipynb":
        # Widget behavior is covered by test_widgets.py; check the notebook wires it up.
        (model_row,) = namespace["manager"].rows.children
        assert model_row.children[2].titles[0].startswith("Xenova/distilgpt2@main")
    assert instances or tokenizers or onnx_models
    assert all(instance.disposed for instance in [*instances, *onnx_models])
    assert all(tokenizer.closed for tokenizer in tokenizers)
    if path.name == "ch01_demo.ipynb":
        assert len(instances) == 2
        assert instances[0].config["generator_model"] == "distilgpt2"
        assert instances[0].config["backend"] == "wasm"
        assert instances[1].config["embedding_model"] == "all-MiniLM-L6-v2"
        assert instances[1].config["embedding_dtype"] == "q8"
    if path.name in {
        "ch01_demo.ipynb",
        "ch11_orchestration.ipynb",
        "ch06_tool-calling.ipynb",
        "ch04_generation-tinyllama.ipynb",
        "ch05_generation-lamini.ipynb",
    }:
        assert instances[0].config["return_full_text"] is False
    if path.name == "ch99_model-info.ipynb":
        assert callable(instances[0].config["progress_callback"])
        assert hosted_checks == ["Xenova/distilgpt2"]
    if path.name == "ch07_streaming.ipynb":
        assert instances[0].config["generator_model"] == "HuggingFaceTB/SmolLM2-135M-Instruct"
        assert len(namespace["chunks"]) > 1
        assert namespace["task"].result() == ["Example "]
    if path.name == "ch23_gemini-nano.ipynb":
        assert instances[0].config["backend"] == "chrome-prompt-api" and len(prompts) == 0
    if path.name == "ch08_token-scores.ipynb":
        assert instances[0].config["do_sample"] is False
        assert namespace["runner_ups"] == [{"text": " alt", "prob": 0.3}] * 2
    if path.name == "ch18_tokenizers.ipynb":
        assert not instances, "The tokenizer notebook must not load model weights"
        assert [t.model for t in tokenizers] == [
            "gpt2",
            "Xenova/bert-base-multilingual-cased",
            "minishlab/potion-base-8M",
        ]
    if path.name == "ch21_webgpu.ipynb":
        assert [instance.config["backend"] for instance in instances] == ["webgpu", "wasm"]
        assert instances[0].config["dtype"] == instances[1].config["dtype"] and prompts[0] == prompts[1]
    if path.name == "ch12_tasks.ipynb":
        tasks = [instance.config["task"] for instance in instances]
        assert tasks == ["zero-shot-classification", "translation", "automatic-speech-recognition"]
    if path.name == "ch13_vision.ipynb":
        # Run the picking cell again: no photo repeats until all 36 have been shown, then it starts over.
        cell = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "count = 8" in "".join(cell["source"])
        )
        namespace["detector"].disposed = False  # the notebook's last cell released it; use it again here
        shown = [[title for title, _ in namespace["photos"]]]
        for _ in range(3):
            await eval(compile(cell, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), namespace)
            shown.append([title for title, _ in namespace["photos"]])
        flat = [title for batch in shown for title in batch]
        assert len(flat) == 32 and len(set(flat)) == 32 and set(namespace["seen"]) == set(flat)
        assert all(isinstance(file, bytes) for _, file in namespace["seen"].values())  # the downloads are kept
        await eval(compile(cell, str(path), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT), namespace)  # 4 left: restart
        assert len(namespace["seen"]) == 8 and len(namespace["photos"]) == 8
        namespace["detector"].disposed = True
        results = namespace["results"]
        assert len(results) == 8 and len(namespace["photos"]) == 8
        assert any(isinstance(r, list) and r for r in results)  # a photo with objects
        assert any(r == [] for r in results)  # one with nothing found
        assert any(isinstance(r, RuntimeError) for r in results)  # one that failed, without losing the others
        tasks = [instance.config["task"] for instance in instances]
        assert tasks == [
            "image-classification",
            "zero-shot-image-classification",
            "image-feature-extraction",
            "object-detection",
        ]
    if path.name == "ch11_orchestration.ipynb":
        assert instances[0].config["generator_model"] == "HuggingFaceTB/SmolLM2-360M-Instruct"
        assert instances[0].config["backend"] == "wasm"
        assert chats
        assert all(messages[0]["role"] == "system" for messages in chats)
        assert all(messages[-1]["role"] == "user" for messages in chats)
        assert not prompts


def test_demo_lists_notebooks_in_file_order():
    demo = json.loads((NOTEBOOKS / "ch01_demo.ipynb").read_text())
    source = demo["cells"][0]["source"]
    links = re.findall(r"\]\(([^)]+\.ipynb)\)", "".join(source) if isinstance(source, list) else source)
    others = sorted(path.name for path in NOTEBOOKS.glob("ch*.ipynb") if path.name != "ch01_demo.ipynb")
    assert links == others
    assert links[-1] == "ch99_model-info.ipynb"


def _run_backend_cell(monkeypatch, fake_js):
    """Run the tool-calling notebook's backend cell with `fake_js` as the js module (None: it cannot be imported)."""
    notebook = json.loads((NOTEBOOKS / "ch06_tool-calling.ipynb").read_text())
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "backend")
    monkeypatch.setitem(sys.modules, "js", fake_js)
    namespace = {}
    code = compile(cell["source"], "ch06", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    asyncio.run(eval(code, namespace))
    return namespace


def _fake_js(probe):
    fake = types.ModuleType("js")
    fake.eval = lambda source: probe  # the cell evaluates a JavaScript function and awaits its call
    return fake


@pytest.mark.parametrize(
    "adapter, backend",
    [
        ("null", "wasm"),
        ('{"fallback": true}', "wasm"),
        ('{"fallback": false}', "webgpu"),
        ('{"fallback": null}', "webgpu"),
    ],
)
def test_tool_calling_notebook_picks_the_backend_from_the_adapter(monkeypatch, adapter, backend):
    # no adapter, a software one, a hardware one, and one whose status the browser hides (Firefox)
    namespace = _run_backend_cell(monkeypatch, _fake_js(AsyncMock(return_value=adapter)))

    assert namespace["backend"] == backend


@pytest.mark.parametrize("failure", ["probe rejects", "no js module"])
def test_tool_calling_notebook_uses_wasm_when_the_adapter_check_cannot_run(monkeypatch, capsys, failure):
    if failure == "no js module":
        fake_js = None  # import js raises ImportError, as outside a browser
    else:
        fake_js = _fake_js(AsyncMock(side_effect=RuntimeError("requestAdapter rejected")))
    namespace = _run_backend_cell(monkeypatch, fake_js)
    printed = capsys.readouterr().out

    assert namespace["backend"] == "wasm" and namespace["adapter"] is None
    # a missing js module is the normal native case and is not reported; a failing check is
    assert ("Could not check" in printed) == (failure == "probe rejects")
