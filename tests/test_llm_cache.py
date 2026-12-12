# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import os
import tempfile
import types
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestClearCache:
    async def test_clear_cache_calls_js_runtime(self):
        from lmlite import clear_cache

        import sys

        mock_js_module = types.ModuleType("js")

        mock_js_module.lmLite = types.SimpleNamespace()
        mock_js_module.lmLite.clearModelCache = AsyncMock(
            return_value={
                "deleted_caches": ["transformers-cache"],
                "deleted_databases": ["transformers_cache"],
            }
        )

        with patch("lmlite._bridge.ensure_runtime"):
            sys.modules["js"] = mock_js_module
            try:
                result = await clear_cache()
                assert result["deleted_caches"] == ["transformers-cache"]
                assert result["deleted_databases"] == ["transformers_cache"]
                mock_js_module.lmLite.clearModelCache.assert_awaited_once()
            finally:
                if "js" in sys.modules:
                    del sys.modules["js"]

    async def test_clear_cache_raises_if_js_symbol_missing(self):
        from lmlite import clear_cache

        import sys

        mock_js_module = types.ModuleType("js")

        mock_js_module.lmLite = types.SimpleNamespace()

        with patch("lmlite._bridge.ensure_runtime"):
            sys.modules["js"] = mock_js_module
            try:
                try:
                    await clear_cache()
                    raise AssertionError("Expected RuntimeError when clearModelCache is missing")
                except RuntimeError as exc:
                    assert "clearModelCache" in str(exc)
            finally:
                if "js" in sys.modules:
                    del sys.modules["js"]


class TestCachedModels:
    @pytest.fixture
    def js(self, monkeypatch):
        import sys

        js = types.ModuleType("js")

        js.lmLite = types.SimpleNamespace()
        monkeypatch.setitem(sys.modules, "js", js)
        monkeypatch.setattr("lmlite._bridge.ensure_runtime", MagicMock())
        return js

    async def test_cached_models_returns_list(self, js):
        from lmlite import cached_models

        entries = [
            {"model_id": "Xenova/gpt2", "revision": "main", "files": ["config.json"], "size": 10},
            {"model_id": None, "revision": None, "files": ["https://example.com/x"], "size": None},
        ]
        js.lmLite.getCachedModels = AsyncMock(return_value=entries)

        assert await cached_models() == entries
        js.lmLite.getCachedModels.assert_awaited_once_with()

    async def test_runtime_without_namespace_asks_for_restart(self, js):
        from lmlite import cached_models

        del js.lmLite  # a kernel still holding a runtime from before globalThis.lmLite
        with pytest.raises(RuntimeError, match="restart the kernel"):
            await cached_models()

    async def test_cached_models_passes_through_none(self, js):
        from lmlite import cached_models

        js.lmLite.getCachedModels = AsyncMock(return_value=None)

        assert await cached_models() is None

    async def test_cached_models_requires_current_runtime(self, js):
        from lmlite import cached_models

        with pytest.raises(RuntimeError, match="getCachedModels"):
            await cached_models()

    async def test_clear_cache_forwards_model(self, js):
        from lmlite import clear_cache

        payload = {"model_id": "gpt2", "deleted_files": ["https://huggingface.co/gpt2/resolve/main/config.json"]}
        js.lmLite.clearModelCache = AsyncMock(return_value=payload)

        assert await clear_cache(model="gpt2") == payload
        js.lmLite.clearModelCache.assert_awaited_once_with("gpt2")

    async def test_clear_cache_forwards_none_by_default(self, js):
        from lmlite import clear_cache

        js.lmLite.clearModelCache = AsyncMock(return_value={"deleted_caches": [], "deleted_databases": []})

        await clear_cache()
        js.lmLite.clearModelCache.assert_awaited_once_with(None)


class TestLLMExportModels:
    """Test TextGenerator.export_models()."""

    async def test_export_models_already_exists(self, capsys):
        """Test that export skips if zip already exists."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        llm = TextGenerator(mock_js_instance, models=["gpt2"])

        with (
            patch("os.path.exists", side_effect=lambda p: "model-Xenova-gpt2@" in p),
            patch("lmlite.models._get_latest_revision", return_value="bf2c7f02e0b826c60d03af341171bde20893da66"),
        ):
            await llm.export_models()

        out = capsys.readouterr().out
        assert "already exported" in out.lower()

    async def test_export_models_string_result(self, capsys):
        """Test handling string result from JS side."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_js_instance.exportModelFiles = AsyncMock(return_value="Export complete")
        llm = TextGenerator(mock_js_instance, models=["gpt2"])

        with patch("os.path.exists", return_value=False):
            await llm.export_models()

        out = capsys.readouterr().out
        assert "Export complete" in out

    async def test_export_models_with_js_files(self, capsys):
        """Test exporting model files when JS returns file objects."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        mock_result = MagicMock()
        mock_result.success = True
        mock_result.model = "gpt2"
        mock_file1 = MagicMock()
        mock_file1.filename = "config.json"
        mock_file1.data.to_py = MagicMock(return_value=b'{"key": "value"}')
        mock_result.files = [mock_file1]
        mock_js_instance.exportModelFiles = AsyncMock(return_value=mock_result)
        llm = TextGenerator(mock_js_instance, models=["gpt2"])

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("os.path.exists", return_value=False), patch("os.makedirs"):
                original_init = zipfile.ZipFile.__init__

                def patched_init(self, file, *args, **kwargs):
                    if isinstance(file, str) and "/drive/models" in file:
                        file = os.path.join(tmpdir, os.path.basename(file))
                    return original_init(self, file, *args, **kwargs)

                with patch.object(zipfile.ZipFile, "__init__", patched_init):
                    await llm.export_models()

        out = capsys.readouterr().out
        assert "Successfully exported" in out
        assert "1 files" in out

    async def test_export_models_no_models(self, capsys):
        """Test export_models when no models are configured."""
        from lmlite import TextGenerator

        mock_js_instance = MagicMock()
        llm = TextGenerator(mock_js_instance)

        await llm.export_models()

        out = capsys.readouterr().out
        assert "no models" in out.lower()


class TestModelInfo:
    @pytest.fixture
    def js(self, monkeypatch):
        import sys

        js = types.ModuleType("js")

        js.lmLite = types.SimpleNamespace()
        monkeypatch.setitem(sys.modules, "js", js)
        monkeypatch.setattr("lmlite._bridge.ensure_runtime", MagicMock())
        return js

    async def test_model_info_returns_js_metadata(self, js):
        from lmlite import TextGenerator, ModelInfo

        payload = {
            "model_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
            "revision": "main",
            "task": "text-generation",
            "backend": "wasm",
            "dtype": "q4",
            "cache_status": "partial",
            "download_bytes": None,
            "files": [{"name": "config.json", "size": 10, "cached": True}],
            "error": None,
        }
        js.lmLite.getModelInfo = AsyncMock(return_value=payload)

        info = await TextGenerator.model_info("HuggingFaceTB/SmolLM2-360M-Instruct", backend="wasm", dtype="q4")

        assert info == ModelInfo(**payload)
        assert info.download_bytes is None
        js.lmLite.getModelInfo.assert_awaited_once_with("HuggingFaceTB/SmolLM2-360M-Instruct", None, "wasm", "q4")

    async def test_model_info_requires_current_runtime(self, js):
        from lmlite import TextGenerator

        with pytest.raises(RuntimeError, match="getModelInfo"):
            await TextGenerator.model_info("gpt2")

    @pytest.mark.parametrize("tag", ["feature-extraction", None])
    async def test_model_task_returns_hub_tag(self, js, tag):
        from lmlite import TextGenerator

        js.lmLite.getModelTask = AsyncMock(return_value=tag)

        assert await TextGenerator.model_task("all-MiniLM-L6-v2") == tag
        js.lmLite.getModelTask.assert_awaited_once_with("all-MiniLM-L6-v2")


class TestModelZipNaming:
    async def test_model_zip_name_includes_default_revision(self):
        from lmlite.models import model_zip_name

        with patch(
            "lmlite.models._get_latest_revision",
            new_callable=AsyncMock,
            return_value="bf2c7f02e0b826c60d03af341171bde20893da66",
        ):
            assert await model_zip_name("gpt2") == "model-Xenova-gpt2@bf2c7f.zip"

    async def test_model_zip_name_keeps_explicit_revision(self):
        from lmlite.models import model_zip_name

        assert await model_zip_name("acme/gpt2@v1") == "model-acme-gpt2@v1.zip"

    async def test_model_zip_name_shortens_full_sha_revision(self):
        from lmlite.models import model_zip_name

        sha = "1234567890abcdef1234567890abcdef12345678"
        assert await model_zip_name(f"acme/gpt2@{sha}") == "model-acme-gpt2@123456.zip"
