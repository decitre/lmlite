# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import types
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestLLMAutoDetect:
    """Test auto-detection and cache injection of local models."""

    async def test_auto_detect_zip_cache_injection(self):
        """Test that zip files are injected into browser cache without filesystem extraction."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "xenova-gpt2.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("Xenova/gpt2/config.json", "{}")
                zf.writestr("Xenova/gpt2/vocab.json", "{}")
                zf.writestr("Xenova/gpt2/onnx/model_quantized.onnx", b"onnx")

            import sys

            mock_js_module = MagicMock()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = AsyncMock(return_value=False)
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")

                    assert mock_js_module.lmLite.loadModelToCache.await_count == 3
                    files_arg = {}
                    for load in mock_js_module.lmLite.loadModelToCache.await_args_list:
                        assert load.args[0] == "gpt2"
                        assert len(load.args[1]) == 1
                        files_arg.update(load.args[1])
                    assert "config.json" in files_arg
                    assert "vocab.json" in files_arg
                    assert files_arg["onnx/model_quantized.onnx"] == b"onnx"

                    # No filesystem extraction
                    assert not os.path.exists(os.path.join(tmpdir, "Xenova"))

                    # Config passed to createRuntime has no use_local_models / emfs_model_uri
                    config = mock_js_module.lmLite.createRuntime.call_args[0][0]
                    if isinstance(config, dict):
                        assert "use_local_models" not in config
                        assert "emfs_model_uri" not in config
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_zip_read_progress(self, capsys):
        """Test read progress reaches completion and excludes unsafe archive paths."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "xenova-gpt2.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("Xenova/gpt2/config.json", b"{}")
                zf.writestr("Xenova/gpt2/onnx/model.onnx", b"weights")
                zf.writestr("Xenova/gpt2/../outside.bin", b"ignored" * 100)

            import sys

            mock_js_module = MagicMock()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = AsyncMock(return_value=False)
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")

                    progress = capsys.readouterr().err
                    assert "100%" in progress
                    assert "Opening local archive for gpt2" in progress
                    assert "Caching gpt2: onnx/model.onnx" in progress
                    assert "Models ready: 100%" in progress

                    files = {}
                    for load in mock_js_module.lmLite.loadModelToCache.await_args_list:
                        files.update(load.args[1])
                    assert set(files) == {"config.json", "onnx/model.onnx"}
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_skips_injection_when_already_cached(self):
        """Test that zip injection is skipped when model is already in browser cache."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "xenova-gpt2.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("Xenova/gpt2/config.json", "{}")

            import sys

            mock_js_module = MagicMock()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = AsyncMock(return_value=True)
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")

                    mock_js_module.lmLite.isModelCached.assert_awaited_once_with("gpt2")
                    mock_js_module.lmLite.loadModelToCache.assert_not_awaited()
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_without_is_model_cached_symbol(self):
        """Test that zip injection still works when js.lmLite.isModelCached is unavailable."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "xenova-gpt2.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("Xenova/gpt2/config.json", "{}")

            import sys

            mock_js_module = types.ModuleType("js")

            mock_js_module.lmLite = types.SimpleNamespace()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")

                    mock_js_module.lmLite.loadModelToCache.assert_awaited_once()
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_full_model_path(self):
        """Test that explicit model paths are passed through without Xenova prefixing."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "model-acme-gpt2@main.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("acme/gpt2/config.json", "{}")

            import sys

            mock_js_module = MagicMock()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = AsyncMock(return_value=False)
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="acme/gpt2")

                    mock_js_module.lmLite.isModelCached.assert_awaited_once_with("acme/gpt2")
                    mock_js_module.lmLite.loadModelToCache.assert_awaited_once()
                    call_args = mock_js_module.lmLite.loadModelToCache.call_args[0]
                    assert call_args[0] == "acme/gpt2"
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_message_when_not_local_nor_cached(self, capsys):
        """Test user-facing message when model is absent locally and in browser cache."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            import sys

            mock_js_module = MagicMock()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = AsyncMock(return_value=False)
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")
                    out = capsys.readouterr().out
                    expected_message = (
                        f"No Xenova/gpt2 model found in {tmpdir}/ nor in browser cache, will download from 🤗"
                    )
                    assert expected_message in out
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_message_when_found_in_browser_cache(self, capsys):
        """Test user-facing message when model is already in browser cache."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            import sys

            mock_js_module = MagicMock()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = AsyncMock(return_value=True)
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")
                    out = capsys.readouterr().out
                    assert "Xenova/gpt2 model found in browser cache" in out
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_checks_all_configured_models(self, capsys):
        """Test generator and embedding models are both checked and reported."""
        from lmlite._session import Session

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "xenova-gpt2.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("Xenova/gpt2/config.json", "{}")

            import sys

            mock_js_module = MagicMock()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = AsyncMock(side_effect=[True, False])
            mock_js_module.lmLite.loadModelToCache = AsyncMock()

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    await Session.create(
                        local_models_path=tmpdir,
                        generator_model="gpt2",
                        embedding_model="all-mpnet-base-v2",
                    )
                    out = capsys.readouterr().out
                    assert "Xenova/gpt2 model found in browser cache" in out
                    assert f"Skipping local zip injection from {zip_path}" in out
                    assert (
                        f"No Xenova/all-mpnet-base-v2 model found in {tmpdir}/ nor in browser cache, "
                        "will download from 🤗" in out
                    )

                    checked_models = [call.args[0] for call in mock_js_module.lmLite.isModelCached.await_args_list]
                    assert checked_models == ["gpt2", "all-mpnet-base-v2"]
                    mock_js_module.lmLite.loadModelToCache.assert_not_awaited()
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_requires_async_is_model_cached(self):
        """Test that isModelCached must be async when provided."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            import sys

            mock_js_module = types.ModuleType("js")

            mock_js_module.lmLite = types.SimpleNamespace()
            mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
            mock_js_module.lmLite.isModelCached = MagicMock(return_value=False)

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = mock_js_module
                try:
                    try:
                        await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")
                        raise AssertionError("Expected TypeError for non-async isModelCached")
                    except TypeError as exc:
                        assert "await" in str(exc).lower()
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]

    async def test_auto_detect_with_js_proxy_like_object(self):
        """Test runtime symbol lookup for js-proxy-like objects (no __dict__)."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()

        class JsProxyLike:
            __slots__ = ("createRuntime", "isModelCached", "loadModelToCache")

        js_proxy_like = JsProxyLike()
        js_proxy_like.createRuntime = MagicMock(return_value=mock_js_instance)
        js_proxy_like.isModelCached = AsyncMock(return_value=False)
        js_proxy_like.loadModelToCache = AsyncMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            zip_path = os.path.join(tmpdir, "xenova-gpt2.zip")
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("Xenova/gpt2/config.json", "{}")

            import sys

            with patch("lmlite._bridge.ensure_runtime"):
                sys.modules["js"] = types.SimpleNamespace(lmLite=js_proxy_like)
                try:
                    await TextGenerator.create(local_models_path=tmpdir, generator_model="gpt2")
                    js_proxy_like.loadModelToCache.assert_awaited_once()
                finally:
                    if "js" in sys.modules:
                        del sys.modules["js"]


class TestProgressRenderer:
    @pytest.mark.parametrize("platform", ["emscripten", "wasi"])
    def test_browser_uses_notebook_widgets_without_monitor_thread(self, monkeypatch, platform):
        import sys

        from tqdm import tqdm as text_tqdm

        from lmlite._bridge import _loading_progress

        notebook = types.ModuleType("tqdm.notebook")
        notebook.IProgress = object()
        notebook.tqdm = MagicMock(monitor_interval=10)
        monkeypatch.setitem(sys.modules, "tqdm.notebook", notebook)
        monkeypatch.setattr(sys, "platform", platform)
        monkeypatch.setattr(text_tqdm, "monitor_interval", 10)
        with patch("tqdm.auto.tqdm") as auto:
            progress = _loading_progress()

        assert text_tqdm.monitor_interval == 0
        assert notebook.tqdm.monitor_interval == 0
        notebook.tqdm.assert_called_once_with(
            desc="Preparing models",
            total=None,
            unit="B",
            unit_scale=True,
            mininterval=0.1,
            bar_format="{desc}",
            disable=False,
        )
        assert progress is notebook.tqdm.return_value
        auto.assert_not_called()

    def test_browser_reports_missing_widget_support_and_uses_threadless_text(self, monkeypatch):
        import sys

        from lmlite._bridge import _loading_progress

        notebook = types.ModuleType("tqdm.notebook")
        notebook.IProgress = None
        notebook.tqdm = MagicMock()
        monkeypatch.setitem(sys.modules, "tqdm.notebook", notebook)
        monkeypatch.setattr(sys, "platform", "emscripten")
        with patch("tqdm.tqdm") as text:
            with pytest.warns(RuntimeWarning, match="Notebook progress widgets are unavailable"):
                progress = _loading_progress()

        assert text.monitor_interval == 0
        assert progress is text.return_value
        notebook.tqdm.assert_not_called()

    def test_without_tqdm_there_is_no_progress_line_and_nothing_fails(self, monkeypatch):
        import sys

        from lmlite._bridge import _loading_progress

        monkeypatch.setitem(sys.modules, "tqdm", None)  # an import of it now raises ImportError
        with _loading_progress() as progress:
            progress.set_description("Checking model")
            progress.bar_format = None
            progress.reset(total=10)
            progress.update(5)

    def test_native_python_keeps_auto_renderer_and_monitor_settings(self, monkeypatch):
        import sys

        from tqdm import tqdm as text_tqdm

        from lmlite._bridge import _loading_progress

        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(text_tqdm, "monitor_interval", 10)
        with patch("tqdm.auto.tqdm") as auto:
            progress = _loading_progress()

        assert progress is auto.return_value
        assert text_tqdm.monitor_interval == 10
