# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""backend="chrome-prompt-api": the kernel's side of the widget, with the page replaced by a function that answers messages."""

import asyncio
import json

import pytest

pytest.importorskip("anywidget")

from lmlite import TextGenerator  # noqa: E402
from lmlite.prompt_api import NO_PAGE, PromptApiHost  # noqa: E402


REAL_OPEN = PromptApiHost._open


class FakePage:
    """Answers the messages the host sends, as the page's runtime does, and keeps them."""

    def __init__(self, host, monkeypatch):
        self.host, self.messages, self.silent = host, [], False
        monkeypatch.setattr(host, "_post", self.receive)
        host._ready.set()  # the view has attached and said so

    def reply(self, message, **fields):
        text = json.dumps({"id": message["id"], **fields})
        asyncio.get_running_loop().call_soon(self.host._receive, text)

    def receive(self, message):
        self.messages.append(message)
        if self.silent or message["op"] == "cancel":
            return
        if message["op"] == "init":
            self.reply(
                message, progress={"model": "gemini-nano", "status": "loading", "file": "", "loaded": 0, "total": 0}
            )
            self.reply(message, done=True)
        elif message["op"] == "dispose":
            self.reply(message, done=True)
        elif message.get("stream"):
            for chunk in ("Hi", " there"):
                self.reply(message, chunk=chunk)
            self.reply(message, done=True)
        elif message["args"] == ["fail"]:
            self.reply(message, error="model crashed")
        else:
            self.reply(message, result=f"{message['method']}: {message['args'][0]}")


@pytest.fixture(autouse=True)
def no_browser(monkeypatch):
    monkeypatch.setattr(PromptApiHost, "_open", lambda self: None)  # the BroadcastChannel needs a browser kernel


@pytest.fixture
def page(monkeypatch):
    return lambda host: FakePage(host, monkeypatch)


CONFIG = {"generator_model": "gemini-nano", "temperature": 0.7, "top_k": 50, "return_full_text": True}


async def test_init_waits_for_the_page_to_say_it_is_ready(page):
    host = PromptApiHost()
    fake = page(host)
    host._ready.clear()
    init = asyncio.ensure_future(host.init(None, CONFIG))
    await asyncio.sleep(0.01)
    assert fake.messages == []  # a message sent before the view listens would be lost
    host._receive('{"ready": true}')
    await init
    assert fake.messages[0]["op"] == "init"


async def test_init_sends_the_config_and_forwards_progress(page):
    host = PromptApiHost()
    fake = page(host)
    progress = []
    await host.init(lambda *args: progress.append(args), CONFIG)
    assert fake.messages == [{"id": 1, "op": "init", "config": CONFIG}]
    assert progress == [("gemini-nano", "loading", "", 0, 0)]


async def test_init_says_so_when_the_page_never_attaches(page):
    host = PromptApiHost()
    with pytest.raises(RuntimeError, match="page did not answer") as error:  # no view ever says it is ready
        await host.init(None, CONFIG, ready_timeout=0.01)
    assert str(error.value) == NO_PAGE


async def test_calls_return_the_pages_result_or_its_error(page):
    host = PromptApiHost()
    page(host)
    assert await host.generate("Say") == "generate: Say"
    assert await host.chat(json.dumps([])) == "chat: []"
    with pytest.raises(RuntimeError, match="model crashed"):
        await host.generate("fail")


async def test_a_stream_reads_chunk_by_chunk_to_the_end(page):
    host = PromptApiHost()
    page(host)
    stream = await host.chatStream("[]")
    assert [await stream.read(), await stream.read(), await stream.read(), await stream.read()] == [
        "Hi",
        " there",
        "",
        "",
    ]
    assert not host._queues and not host._running


async def test_cancel_reaches_the_page_only_while_something_runs(page):
    host = PromptApiHost()
    fake = page(host)
    assert await host.cancel() is False and not fake.messages
    fake.silent = True  # the page is busy generating
    stream = await host.generateStream("Say")
    assert await host.cancel() is True
    assert fake.messages[-1] == {"op": "cancel"}
    assert stream._id in host._running


async def test_token_probabilities_are_not_available(page):
    host = PromptApiHost()
    page(host)
    with pytest.raises(NotImplementedError, match="token probabilities"):
        await host.chatTokens("[]", 1)


async def test_text_generator_create_chats_through_the_widget(monkeypatch):
    shown = []
    monkeypatch.setattr("IPython.display.display", shown.append)
    monkeypatch.setattr(PromptApiHost, "_open", lambda self: setattr(self, "_page", FakePage(self, monkeypatch)))
    llm = await TextGenerator.create(generator_model="gemini-nano", backend="chrome-prompt-api", quiet=True)
    assert shown == [llm.js] and llm.backend == "chrome-prompt-api" and llm.backend_fallback_reason is None
    assert await llm.chat([{"role": "user", "content": "Hello"}]) == 'chat: [{"role": "user", "content": "Hello"}]'
    assert [chunk async for chunk in llm.chat_stream([{"role": "user", "content": "Hello"}])] == ["Hi", " there"]
    await llm.dispose()


def test_a_kernel_calls_the_prompt_api_itself_only_when_it_can_see_it(monkeypatch):
    import sys
    import types

    from lmlite._session import _kernel_has_prompt_api

    monkeypatch.setitem(sys.modules, "js", None)  # no browser: the import fails
    assert _kernel_has_prompt_api() is False
    for visible in (True, False):
        fake = types.ModuleType("js")
        fake.eval = lambda source, visible=visible: visible and "LanguageModel" in source
        monkeypatch.setitem(sys.modules, "js", fake)
        assert _kernel_has_prompt_api() is visible


def test_the_host_talks_over_its_own_broadcast_channel(monkeypatch):
    import sys
    import types

    posted, closed, ports = [], [], {}

    def new(name):
        ports[name] = types.SimpleNamespace(
            postMessage=posted.append, close=lambda: closed.append(name), onmessage=None
        )
        return ports[name]

    fake_js = types.ModuleType("js")
    fake_js.BroadcastChannel = types.SimpleNamespace(new=new)
    monkeypatch.setitem(sys.modules, "js", fake_js)
    monkeypatch.setattr(PromptApiHost, "_open", REAL_OPEN)

    host, other = PromptApiHost(), PromptApiHost()
    assert host.channel.startswith("lmlite-chrome-prompt-api-") and host.channel in ports
    assert host.channel != other.channel  # a second notebook or tab does not hear this one
    ports[host.channel].onmessage(types.SimpleNamespace(data='{"ready": true}'))  # what the page's view sends
    assert host._ready.is_set() and not other._ready.is_set()
    host._post({"op": "cancel"})
    assert posted == ['{"op": "cancel"}']
    host._scope.close()
    assert closed == [host.channel]


SCHEMA = {"type": "object", "properties": {"tool": {"enum": ["get_time"]}}, "required": ["tool"]}


async def test_a_schema_crosses_to_the_page_with_generation_chat_and_streams(page):
    host = PromptApiHost()
    fake = page(host)
    llm = TextGenerator.__new__(TextGenerator)
    llm.js = host
    await llm.chat([], schema=SCHEMA)
    await llm.generate("Say", schema=SCHEMA)
    assert [chunk async for chunk in llm.chat_stream([], schema=SCHEMA)] == ["Hi", " there"]
    assert [chunk async for chunk in llm.generate_stream("Say", schema=SCHEMA)] == ["Hi", " there"]
    calls = [message for message in fake.messages if message["op"] == "run"]
    assert [call["method"] for call in calls] == ["chat", "generateConstrained", "chatStream", "generateStream"]
    assert all(json.loads(call["args"][1]) == SCHEMA for call in calls)
    with pytest.raises(TypeError, match="as a dict"):
        await llm.chat([], schema="{}")


async def test_a_schema_is_refused_on_a_backend_that_cannot_constrain():
    llm = TextGenerator.__new__(TextGenerator)
    llm.js = type("Runtime", (), {"backend": "wasm"})()
    for call in (llm.chat([], schema=SCHEMA), llm.generate("Say", schema=SCHEMA)):
        with pytest.raises(ValueError, match="chrome-prompt-api"):
            await call
    for stream in (llm.chat_stream, llm.generate_stream):
        with pytest.raises(ValueError, match="chrome-prompt-api"):
            stream([], schema=SCHEMA)


PREFERRED = {"generator_model": "gemini-nano", "backend": "chrome-prompt-api"}
OTHER = {"generator_model": "HuggingFaceTB/SmolLM2-135M-Instruct", "backend": "wasm"}


@pytest.fixture
def loads(monkeypatch):
    """Session.create replaced: ``loads.errors[backend]`` is raised, anything else loads."""
    from lmlite._session import Session

    async def create(cls, progress_callback=None, **overrides):
        seen.calls.append(overrides)
        error = seen.errors.get(overrides["backend"])
        if progress_callback is not None:
            progress_callback({"status": "error" if error else "ready"})
        if error:
            raise error
        return cls(type("Runtime", (), {"backend": overrides["backend"], "fallbackReason": None})())

    seen = type("Loads", (), {"calls": [], "errors": {}})()
    monkeypatch.setattr(Session, "create", classmethod(create))
    return seen


async def test_a_preferred_backend_that_loads_leaves_the_fallback_alone(loads):
    llm = await TextGenerator.create(**PREFERRED, fallback=OTHER)
    assert (llm.model, llm.backend, llm.backend_fallback_reason) == ("gemini-nano", "chrome-prompt-api", None)
    assert len(loads.calls) == 1


async def test_a_failed_load_switches_to_the_fallback_and_says_why(loads):
    loads.errors["chrome-prompt-api"] = RuntimeError("no LanguageModel")
    events = []
    llm = await TextGenerator.create(events.append, **PREFERRED, fallback=OTHER, quiet=True, max_new_tokens=8)
    assert (llm.model, llm.backend) == (OTHER["generator_model"], "wasm")
    assert llm.backend_fallback_reason == "gemini-nano on chrome-prompt-api failed to load: no LanguageModel"
    assert loads.calls[1] == {**OTHER, "quiet": True, "max_new_tokens": 8}
    assert events == [{"status": "ready"}]  # the first attempt's "error" is not the end of the load


async def test_without_a_fallback_or_when_interrupted_nothing_else_is_loaded(loads):
    import asyncio

    for error, fallback in (
        (RuntimeError("failed"), None),
        (asyncio.CancelledError(), OTHER),
        (KeyboardInterrupt(), OTHER),
    ):
        loads.errors["chrome-prompt-api"], loads.calls[:] = error, []
        with pytest.raises(type(error)):
            await TextGenerator.create(**PREFERRED, fallback=fallback)
        assert len(loads.calls) == 1


async def test_a_fallback_must_name_its_model_and_backend(loads):
    with pytest.raises(ValueError, match="generator_model and backend"):
        await TextGenerator.create(**PREFERRED, fallback={"backend": "wasm"})
    assert not loads.calls


async def test_capabilities_asks_the_page_about_the_prompt_api_and_removes_the_widget(monkeypatch):
    from lmlite import capabilities, models

    async def probe():
        return {"webgpu": True, "wasm": True, "prompt_api": "missing"}  # what a worker kernel sees

    closed = []
    monkeypatch.setattr(models, "_js_function", lambda name: probe)
    monkeypatch.setattr("IPython.display.display", lambda widget: None)
    monkeypatch.setattr(PromptApiHost, "close", lambda self: closed.append(self))

    def answer(host):
        fake = FakePage(host, monkeypatch)
        fake.receive = lambda message: fake.reply(message, result="downloadable")
        monkeypatch.setattr(host, "_post", fake.receive)

    monkeypatch.setattr(PromptApiHost, "_open", answer)
    found = await capabilities()
    assert (found.webgpu, found.wasm, found.prompt_api) == (True, True, "downloadable") and len(closed) == 1

    async def silent(self, ready_timeout=30):
        raise RuntimeError(NO_PAGE)

    monkeypatch.setattr(PromptApiHost, "availability", silent)
    assert (await capabilities()).prompt_api == "unknown" and len(closed) == 2


async def test_an_interrupted_init_removes_the_widget(monkeypatch):
    import asyncio

    closed = []

    async def interrupted(self, *args):
        raise asyncio.CancelledError

    monkeypatch.setattr("IPython.display.display", lambda widget: None)
    monkeypatch.setattr(PromptApiHost, "init", interrupted)
    monkeypatch.setattr(PromptApiHost, "close", lambda self: closed.append(self))
    with pytest.raises(asyncio.CancelledError):
        await TextGenerator.create(**PREFERRED, quiet=True)
    assert len(closed) == 1
