# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

"""``backend="chrome-prompt-api"``: Gemini Nano, through Chrome's built-in Prompt API, in a JupyterLite notebook.

Kernels run in a Web Worker, which has no ``LanguageModel``, so a widget runs the runtime on the page (like the
microphone widget). It carries the code to the page only: the calls travel over a ``BroadcastChannel`` between the page
and the kernel's worker, because some JupyterLite kernels (the hosted site's) deliver widget messages only between cells,
while a cell that awaits the model needs the replies at once. Imported by ``TextGenerator.create()`` when needed; it
needs ``pip install 'lmlite[audio]'`` for anywidget.
"""

import asyncio
import contextlib
import itertools
import json
import uuid
from importlib.resources import files

import anywidget
import traitlets

from ._bridge import _js_callable

_ESM = """
const hosts = new WeakSet();  // a model is attached once, however many views show it
export default {
  async render({ model, el }) {
    const status = document.createElement("span");
    const button = document.createElement("button");
    button.textContent = "Download Gemini Nano";
    button.style.display = "none";
    el.append(button, status);
    status.textContent = "Gemini Nano: waiting for the notebook";
    if (hosts.has(model)) {
      return;
    }
    hosts.add(model);
    if (!globalThis.lmLite?.attachPromptApiHost) {
      // The page has no lmLite yet (the kernel's copy lives in its worker): load the runtime from the widget.
      const url = URL.createObjectURL(new Blob([model.get("runtime")], { type: "text/javascript" }));
      try {
        await import(url);
      } finally {
        URL.revokeObjectURL(url);
      }
    }
    const channel = new BroadcastChannel(model.get("channel"));
    globalThis.lmLite.attachPromptApiHost({
      send: (message) => channel.postMessage(JSON.stringify(message)),
      onMessage: (handler) => {
        channel.onmessage = (event) => handler(JSON.parse(event.data));
      },
      askClick: () => new Promise((resolve) => {
        status.textContent = "Chrome starts the download from a click:";
        button.style.display = "";
        button.onclick = () => {
          button.style.display = "none";
          status.textContent = "Gemini Nano: downloading";
          resolve();
        };
      }),
    });
    channel.postMessage(JSON.stringify({ ready: true }));  // messages are not kept for a view that is not listening yet
    status.textContent = "Gemini Nano: connected";
  },
};
"""

NO_PAGE = (
    "The page did not answer. backend='chrome-prompt-api' runs on the page through a widget: it must be shown (it is "
    "displayed by create()), in Chrome, and not closed or reloaded."
)


class _Done:
    """An awaitable that is already finished, for a call the kernel makes without waiting."""

    def __init__(self, value):
        self.value = value

    def __await__(self):
        return self.value
        yield  # makes this a generator


class _Stream:
    """What the runtime's streams return to ``TextGenerator``: ``read()`` gives the next chunk, ``""`` at the end."""

    def __init__(self, host, call_id, queue):
        self._host, self._id, self._queue, self._finished = host, call_id, queue, False

    async def read(self):
        if self._finished:
            return ""
        try:
            reply = await self._queue.get()
            if "error" in reply:
                raise RuntimeError(reply["error"])
            if "chunk" in reply:
                return reply["chunk"]
        except BaseException:
            self._finish()
            raise
        self._finish()
        return ""

    def _finish(self):
        self._finished = True
        self._host._end(self._id)


class PromptApiHost(anywidget.AnyWidget):
    """The widget that runs Gemini Nano on the page, and the object ``TextGenerator`` talks to."""

    _esm = _ESM
    runtime = traitlets.Unicode().tag(sync=True)
    channel = traitlets.Unicode().tag(sync=True)  # the BroadcastChannel the page and the kernel talk over
    backend = "chrome-prompt-api"
    fallbackReason = None  # there is no other backend to fall back from

    def __init__(self, **kwargs):
        channel = f"lmlite-chrome-prompt-api-{uuid.uuid4().hex}"  # one per widget: other tabs and notebooks stay out
        super().__init__(runtime=files("lmlite").joinpath("lmlite.js").read_text(), channel=channel, **kwargs)
        self._ids = itertools.count(1)
        self._queues = {}  # id -> the replies of a call in progress
        self._running = set()  # ids of the generations in progress
        self._ready = asyncio.Event()  # the page is listening
        self._scope = contextlib.ExitStack()  # holds the channel and its callback until dispose()
        self._open()

    def _open(self):
        """Listen on the channel from the kernel's worker, where the page's view answers."""
        import js

        callback = self._scope.enter_context(_js_callable(lambda event: self._receive(str(event.data))))
        self._port = js.BroadcastChannel.new(self.channel)
        self._port.onmessage = callback
        self._scope.callback(self._port.close)

    def _post(self, message):
        self._port.postMessage(json.dumps(message))

    def _receive(self, text):
        content = json.loads(text)
        if content.get("ready"):
            self._ready.set()
        queue = self._queues.get(content.get("id"))
        if queue is not None:
            queue.put_nowait(content)

    def _start(self, message, running=False):
        call_id = next(self._ids)
        queue = self._queues[call_id] = asyncio.Queue()
        if running:
            self._running.add(call_id)
        self._post({"id": call_id, **message})
        return call_id, queue

    def _end(self, call_id):
        self._queues.pop(call_id, None)
        self._running.discard(call_id)

    async def _result(self, call_id, queue, on_progress=None):
        try:
            while True:
                reply = await queue.get()
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                if "progress" in reply and on_progress:
                    on_progress(*(reply["progress"][key] for key in ("model", "status", "file", "loaded", "total")))
                elif "result" in reply:
                    return reply["result"]
                elif reply.get("done"):
                    return None
        finally:
            self._end(call_id)

    async def _wait_for_page(self, ready_timeout):
        try:
            await asyncio.wait_for(self._ready.wait(), ready_timeout)
        except asyncio.TimeoutError:
            raise RuntimeError(NO_PAGE) from None

    async def init(self, on_progress, config, ready_timeout=30):
        """Create the runtime on the page. Chrome may ask for a click (a button appears) to download the model."""
        await self._wait_for_page(ready_timeout)
        call_id, queue = self._start({"op": "init", "config": config})
        await self._result(call_id, queue, on_progress)

    async def availability(self, ready_timeout=30):
        """What the page's ``LanguageModel`` says, or ``"missing"``. It starts no download."""
        await self._wait_for_page(ready_timeout)
        return await self._result(*self._start({"op": "availability"}))

    def abandon(self):
        """Close the channel and remove the widget, so that a button left on the page cannot start a download."""
        self._scope.close()
        self.close()

    async def _run(self, method, *args):
        call_id, queue = self._start({"op": "run", "method": method, "args": list(args)}, running=True)
        return await self._result(call_id, queue)

    async def _stream(self, method, *args):
        call_id, queue = self._start({"op": "run", "method": method, "args": list(args), "stream": True}, running=True)
        return _Stream(self, call_id, queue)

    # The calls TextGenerator makes on a runtime.

    def generate(self, prompt):
        return self._run("generate", prompt)

    # ``schema`` is at most one argument, a JSON Schema as JSON text.

    def generateConstrained(self, prompt, schema):
        return self._run("generateConstrained", prompt, schema)

    def chat(self, messages_json, *schema):
        return self._run("chat", messages_json, *schema)

    def chatStream(self, messages_json, *schema):
        return self._stream("chatStream", messages_json, *schema)

    def generateStream(self, prompt, *schema):
        return self._stream("generateStream", prompt, *schema)

    async def chatTokens(self, *args):
        raise NotImplementedError(
            "The Prompt API gives no token probabilities: use chat_stream() or generate_stream()."
        )

    generateTokens = chatTokens

    def cancel(self):
        running = bool(self._running)
        if running:
            self._post({"op": "cancel"})
        return _Done(running)

    async def dispose(self):
        call_id, queue = self._start({"op": "dispose"})
        await self._result(call_id, queue)
        self._scope.close()
