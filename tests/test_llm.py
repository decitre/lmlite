# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import json
import types
from unittest.mock import AsyncMock, MagicMock, call

import pytest


class TestVersion:
    """Test version module."""

    def test_version_exists(self):
        """Test that version is defined."""
        from lmlite.version import __version__

        assert __version__ is not None
        assert isinstance(__version__, str)
        assert len(__version__) > 0


class TestLLMDefaults:
    """Test TextGenerator class defaults and configuration."""

    def test_defaults(self):
        from lmlite import TextGenerator

        assert TextGenerator.DEFAULTS["generator_model"] is None
        assert TextGenerator.DEFAULTS["embedding_model"] is None
        assert TextGenerator.DEFAULTS["classification_model"] is None
        assert TextGenerator.DEFAULTS["backend"] == "wasm"
        assert TextGenerator.DEFAULTS["embedding_backend"] is None
        assert TextGenerator.DEFAULTS["dtype"] is None
        assert TextGenerator.DEFAULTS["dtype_fallbacks"] is None
        assert TextGenerator.DEFAULTS["embedding_dtype"] is None
        assert TextGenerator.DEFAULTS["max_new_tokens"] == 50
        assert TextGenerator.DEFAULTS["return_full_text"] is True
        assert TextGenerator.DEFAULTS["temperature"] == 0.7
        assert TextGenerator.DEFAULTS["top_k"] == 50
        assert TextGenerator.DEFAULTS["do_sample"] is True
        assert TextGenerator.DEFAULTS["local_models_path"] == "/drive/models"
        assert TextGenerator.DEFAULTS["auto_detect_local"] is True


class TestLLMDispose:
    async def test_dispose_forwards_to_js(self):
        from lmlite import TextGenerator

        instance = MagicMock()
        instance.dispose = AsyncMock()
        llm = TextGenerator(instance)
        await llm.dispose()
        instance.dispose.assert_awaited_once_with()

    async def test_dispose_propagates_cleanup_errors(self):
        from lmlite import TextGenerator

        instance = MagicMock()
        instance.dispose = AsyncMock(side_effect=RuntimeError("session release failed"))
        with pytest.raises(RuntimeError, match="session release failed"):
            await TextGenerator(instance).dispose()


class TestLLMGenerate:
    """Test TextGenerator text generation."""

    async def test_generate(self):
        """Test generate method calls JS instance."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.generate = AsyncMock(return_value="Generated text")

        llm = TextGenerator(mock_js_instance)
        result = await llm.generate("Test prompt")

        assert result == "Generated text"
        mock_js_instance.generate.assert_awaited_once_with("Test prompt")


class TestLLMEmbed:
    """Test TextGenerator embedding generation."""

    async def test_embed(self):
        """Test embed method calls JS instance and returns list."""
        from lmlite import Embedder

        mock_js_instance = MagicMock()
        # JS returns a JS array-like object
        mock_vec = [0.1, 0.2, 0.3]
        mock_js_instance.embed = AsyncMock(return_value=mock_vec)

        llm = Embedder(mock_js_instance)
        result = await llm.embed("Test text")

        assert result == [0.1, 0.2, 0.3]
        mock_js_instance.embed.assert_awaited_once_with("Test text")


class TestLLMClassify:
    """Test TextGenerator text classification."""

    async def test_classify_default_top_k(self):
        from lmlite import Classifier

        mock_js_instance = MagicMock()
        mock_js_instance.classify = AsyncMock(return_value=[{"label": "POSITIVE", "score": 0.99}])

        llm = Classifier(mock_js_instance)
        result = await llm.classify("Great movie")

        assert result[0]["label"] == "POSITIVE"
        mock_js_instance.classify.assert_awaited_once_with("Great movie")

    async def test_classify_with_top_k(self):
        from lmlite import Classifier

        mock_js_instance = MagicMock()
        mock_js_instance.classify = AsyncMock(return_value=[{"label": "POSITIVE", "score": 0.99}])

        llm = Classifier(mock_js_instance)
        await llm.classify("Great movie", top_k=2)

        mock_js_instance.classify.assert_awaited_once_with("Great movie", 2)

    async def test_classify_converts_nested_proxy_items(self):
        from lmlite import Classifier

        class JsProxyLabel:
            def __init__(self, payload):
                self.payload = payload

            def to_py(self):
                return self.payload

        proxy_item = JsProxyLabel({"label": "POSITIVE", "score": 0.99})

        mock_js_instance = MagicMock()
        mock_js_instance.classify = AsyncMock(return_value=[proxy_item])
        llm = Classifier(mock_js_instance)

        import sys

        mock_pyodide_ffi = types.ModuleType("pyodide.ffi")
        mock_pyodide_ffi.to_py = MagicMock(side_effect=lambda value: value)
        pyodide_backup = sys.modules.pop("pyodide", None)
        pyodide_ffi_backup = sys.modules.pop("pyodide.ffi", None)
        sys.modules["pyodide.ffi"] = mock_pyodide_ffi

        try:
            result = await llm.classify("Great movie")
            assert result[0]["label"] == "POSITIVE"
            assert result[0]["score"] == 0.99
        finally:
            if "pyodide.ffi" in sys.modules:
                del sys.modules["pyodide.ffi"]
            if pyodide_backup:
                sys.modules["pyodide"] = pyodide_backup
            if pyodide_ffi_backup:
                sys.modules["pyodide.ffi"] = pyodide_ffi_backup


class TestLLMChat:
    """Test TextGenerator chat functionality."""

    async def test_chat_single_message(self):
        """Test chat with single user message."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.chat = AsyncMock(return_value="Hi there!")

        llm = TextGenerator(mock_js_instance)
        messages = [{"role": "user", "content": "Hello"}]
        result = await llm.chat(messages)

        assert result == "Hi there!"
        mock_js_instance.chat.assert_awaited_once_with(json.dumps(messages))

    async def test_chat_conversation_history(self):
        """Test chat with conversation history."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.chat = AsyncMock(return_value="I'm doing well!")

        llm = TextGenerator(mock_js_instance)
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "How are you?"},
        ]
        result = await llm.chat(messages)

        assert "I'm doing well" in result
        mock_js_instance.chat.assert_awaited_once_with(json.dumps(messages))

    async def test_chat_custom_role(self):
        """Test chat with custom role (not user/assistant)."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.chat = AsyncMock(return_value="Response")

        llm = TextGenerator(mock_js_instance)
        messages = [{"role": "custom", "content": "test"}]
        result = await llm.chat(messages)

        assert result == "Response"

    async def test_chat_pyodide_uses_json_bridge(self, monkeypatch):
        import sys

        from lmlite import TextGenerator

        ffi = types.ModuleType("pyodide.ffi")
        ffi.to_js = MagicMock(side_effect=AssertionError("Chat must not require FFI conversion"))
        js = types.ModuleType("js")
        js.lmLite = types.SimpleNamespace()
        js.Object = MagicMock()
        monkeypatch.setitem(sys.modules, "pyodide.ffi", ffi)
        monkeypatch.setitem(sys.modules, "js", js)
        instance = MagicMock(chat=AsyncMock(return_value="Answer"))
        messages = [{"role": "user", "content": "Hello"}]

        assert await TextGenerator(instance).chat(messages) == "Answer"
        ffi.to_js.assert_not_called()
        instance.chat.assert_awaited_once_with(json.dumps(messages))

    @pytest.mark.parametrize("compatibility_module", [True, False])
    async def test_chat_xeus_uses_json_with_or_without_pyodide_shim(self, monkeypatch, compatibility_module):
        import sys

        from lmlite import TextGenerator

        ffi = types.ModuleType("pyodide.ffi")

        def to_js(value):
            raise AssertionError("Chat must not call the Xeus compatibility converter")

        ffi.to_js = MagicMock(side_effect=to_js)
        monkeypatch.setitem(sys.modules, "pyodide.ffi", ffi if compatibility_module else None)
        pyjs = types.ModuleType("pyjs")
        pyjs.to_js = MagicMock(side_effect=to_js)
        monkeypatch.setitem(sys.modules, "pyjs", pyjs)
        instance = MagicMock(chat=AsyncMock(return_value="Answer"))
        messages = [{"role": "user", "content": 'Bonjour \u00e9\n"quoted" <|im_start|>'}]

        assert await TextGenerator(instance).chat(messages) == "Answer"
        pyjs.to_js.assert_not_called()
        ffi.to_js.assert_not_called()
        instance.chat.assert_awaited_once_with(json.dumps(messages))
        assert json.loads(instance.chat.call_args.args[0]) == messages

    async def test_chat_propagates_errors(self):
        from lmlite import TextGenerator

        instance = MagicMock(chat=AsyncMock(side_effect=RuntimeError("template error")))
        with pytest.raises(RuntimeError, match="template error"):
            await TextGenerator(instance).chat([{"role": "user", "content": "Hello"}])


class TestLLMStreaming:
    @staticmethod
    def _instance(*chunks):
        stream = MagicMock(read=AsyncMock(side_effect=chunks))
        return MagicMock(chatStream=AsyncMock(return_value=stream), generateStream=AsyncMock(return_value=stream))

    async def test_chat_stream_yields_chunks_until_end(self):
        from lmlite import TextGenerator

        instance = self._instance(" Hel", "lo", "")
        messages = [{"role": "user", "content": "Hi"}]
        stream = TextGenerator(instance).chat_stream(messages)
        instance.chatStream.assert_not_called()  # lazy until iterated
        assert [chunk async for chunk in stream] == [" Hel", "lo"]
        instance.chatStream.assert_awaited_once_with(json.dumps(messages))
        instance.cancel.assert_not_called()

    async def test_generate_stream(self):
        from lmlite import TextGenerator

        instance = self._instance("a", "")
        assert [chunk async for chunk in TextGenerator(instance).generate_stream("p")] == ["a"]
        instance.generateStream.assert_awaited_once_with("p")

    async def test_closing_stream_early_cancels(self):
        from lmlite import TextGenerator

        instance = self._instance("a", "b", "")
        stream = TextGenerator(instance).chat_stream([{"role": "user", "content": "Hi"}])
        assert await anext(stream) == "a"
        await stream.aclose()
        instance.cancel.assert_called_once_with()

    async def test_stream_error_propagates(self):
        from lmlite import TextGenerator

        instance = self._instance("a", RuntimeError("generation failed"))
        with pytest.raises(RuntimeError, match="generation failed"):
            [chunk async for chunk in TextGenerator(instance).chat_stream([{"role": "user", "content": "Hi"}])]

    async def test_chat_tokens_parses_json_records(self):
        from lmlite import TextGenerator

        record = {"text": " Hi", "prob": 0.6, "alternatives": [{"text": " Hello", "prob": 0.3}]}
        stream = MagicMock(read=AsyncMock(side_effect=[json.dumps(record), ""]))
        instance = MagicMock(chatTokens=AsyncMock(return_value=stream), generateTokens=AsyncMock(return_value=stream))
        messages = [{"role": "user", "content": "Hi"}]
        assert [t async for t in TextGenerator(instance).chat_tokens(messages, alternatives=2)] == [record]
        instance.chatTokens.assert_awaited_once_with(json.dumps(messages), 2)
        stream.read.side_effect = [json.dumps(record), ""]
        assert [t async for t in TextGenerator(instance).generate_tokens("p")] == [record]
        instance.generateTokens.assert_awaited_once_with("p", 1)

    @pytest.mark.parametrize("alternatives", [-1, 1.5, True, "2"])
    def test_tokens_reject_invalid_alternatives(self, alternatives):
        from lmlite import TextGenerator

        with pytest.raises(ValueError, match="alternatives"):
            TextGenerator(MagicMock()).chat_tokens([], alternatives=alternatives)
        with pytest.raises(ValueError, match="alternatives"):
            TextGenerator(MagicMock()).generate_tokens("p", alternatives=alternatives)

    async def test_cancel(self):
        from lmlite import TextGenerator

        instance = MagicMock(cancel=AsyncMock(return_value=True))
        assert await TextGenerator(instance).cancel() is True
        instance.cancel.assert_awaited_once_with()


class TestTokenizer:
    @pytest.fixture
    def js(self, monkeypatch):
        import sys

        js = types.ModuleType("js")
        handle = types.SimpleNamespace(
            vocab_size=3,
            encode=MagicMock(side_effect=lambda text, special: json.dumps([len(text)] + ([1] if special else []))),
            decode=MagicMock(return_value="ab"),
        )
        js.lmLite = types.SimpleNamespace(loadTokenizer=AsyncMock(return_value=handle))
        monkeypatch.setitem(sys.modules, "js", js)
        monkeypatch.setattr("lmlite._bridge.ensure_runtime", MagicMock())
        return js

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"model": "org/m", "tokenizer_json": "t.json"}, {"model": "org/m", "tokenizer_config": "c.json"}],
    )
    async def test_argument_rules_fail_before_loading(self, js, kwargs):
        from lmlite import TextGenerator

        with pytest.raises(ValueError):
            await TextGenerator.tokenizer(**kwargs)
        js.lmLite.loadTokenizer.assert_not_awaited()

    async def test_encode_is_sync_and_returns_plain_ints(self, js):
        from lmlite import TextGenerator, Tokenizer

        tok = await TextGenerator.tokenizer(tokenizer_json="files/models/org/m/tokenizer.json")

        js.lmLite.loadTokenizer.assert_awaited_once_with(None, "files/models/org/m/tokenizer.json", None, None)
        assert isinstance(tok, Tokenizer) and tok.vocab_size == 3
        ids = tok.encode("abc")
        assert ids == [3] and all(type(i) is int for i in ids)
        assert tok.encode("abc", add_special_tokens=True) == [3, 1]
        assert tok.decode([1, 2]) == "ab"
        tok._js.decode.assert_called_once_with("[1, 2]")
        with pytest.raises(TypeError):
            tok.encode(b"abc")

    async def test_close_is_idempotent_and_blocks_use(self, js):
        from lmlite import TextGenerator

        tok = await TextGenerator.tokenizer("org/m")
        tok.close()
        tok.close()
        with pytest.raises(RuntimeError, match="closed"):
            tok.encode("a")

    async def test_bridge_without_sync_results_fails_at_load_time(self, js):
        from lmlite import TextGenerator

        js.lmLite.loadTokenizer.return_value.encode = MagicMock(return_value=object())  # e.g. a Promise proxy
        with pytest.raises(RuntimeError, match="synchronously"):
            await TextGenerator.tokenizer("org/m")


class TestHostedBase:
    @pytest.fixture
    def js(self, monkeypatch):
        import sys

        js = types.ModuleType("js")
        js.lmLite = types.SimpleNamespace(getHostedModelBase=AsyncMock(return_value="https://example.test/models/"))
        monkeypatch.setitem(sys.modules, "js", js)
        ensure = MagicMock()
        monkeypatch.setattr("lmlite._bridge.ensure_runtime", ensure)
        js.ensure_runtime = ensure
        return js

    async def test_returns_base_after_initializing_bridge(self, js):
        from lmlite import TextGenerator

        assert await TextGenerator.hosted_base("org/m", hosted_models_url="https://example.test/models") == (
            "https://example.test/models/"
        )
        js.ensure_runtime.assert_called_once()
        js.lmLite.getHostedModelBase.assert_awaited_once_with("org/m", "https://example.test/models")

    async def test_returns_none_when_not_hosted(self, js):
        from lmlite import TextGenerator

        js.lmLite.getHostedModelBase.return_value = None
        assert await TextGenerator.hosted_base("org/m") is None
        js.lmLite.getHostedModelBase.assert_awaited_once_with("org/m", None)


class TestTopLevelFunctions:
    """``lmlite.pipeline`` and the other functions that are not about language models are the implementations;
    the ``TextGenerator`` class methods of the same names call them."""

    @pytest.mark.parametrize("name", ["pipeline", "tokenizer", "model_info", "model_task", "hosted_base"])
    def test_signature_matches_the_class_method(self, name):
        import inspect

        import lmlite

        assert name in lmlite.__all__
        assert inspect.signature(getattr(lmlite, name)) == inspect.signature(getattr(lmlite.TextGenerator, name))

    @pytest.mark.parametrize(
        ("name", "args", "kwargs", "expected"),
        [
            ("pipeline", ("translation", "m"), {"backend": "wasm"}, (("translation", "m"), {"backend": "wasm"})),
            (
                "tokenizer",
                ("m",),
                {"hosted_models_url": "u"},
                (("m",), {"tokenizer_json": None, "tokenizer_config": None, "hosted_models_url": "u"}),
            ),
            ("model_info", ("m", "text-generation"), {"dtype": "q4"}, (("m", "text-generation", "wasm", "q4"), {})),
            ("model_task", ("m",), {}, (("m",), {})),
            ("hosted_base", ("m",), {"hosted_models_url": "u"}, (("m",), {"hosted_models_url": "u"})),
        ],
    )
    async def test_the_class_methods_call_the_functions(self, monkeypatch, name, args, kwargs, expected):
        import lmlite.text_generator

        function = AsyncMock(return_value="result")
        monkeypatch.setattr(lmlite.text_generator, name, function)

        assert await getattr(lmlite.TextGenerator, name)(*args, **kwargs) == "result"
        assert function.await_args == call(*expected[0], **expected[1])


def test_backend_reports_the_backend_that_ran():
    import types

    from lmlite import Embedder, TextGenerator

    assert TextGenerator(types.SimpleNamespace(backend="wasm")).backend == "wasm"
    assert TextGenerator(types.SimpleNamespace()).backend == "native"
    assert Embedder(types.SimpleNamespace(embeddingBackend="wasm")).backend == "wasm"
    assert Embedder(types.SimpleNamespace(embeddingBackend=None)).backend is None
    assert Embedder(types.SimpleNamespace()).backend == "native"


def test_backend_fallback_reason():
    import types

    from lmlite import TextGenerator

    assert (
        TextGenerator(types.SimpleNamespace(fallbackReason="no WebGPU adapter")).backend_fallback_reason
        == "no WebGPU adapter"
    )
    assert TextGenerator(types.SimpleNamespace(fallbackReason=None)).backend_fallback_reason is None
    assert TextGenerator(types.SimpleNamespace()).backend_fallback_reason is None


def test_llm_is_a_deprecated_alias_of_text_generator():
    import lmlite

    with pytest.warns(DeprecationWarning, match="renamed TextGenerator"):
        assert lmlite.LLM is lmlite.TextGenerator
    with pytest.warns(DeprecationWarning):
        from lmlite import LLM  # noqa: F401
    with pytest.raises(AttributeError):
        lmlite.NoSuchName  # noqa: B018
