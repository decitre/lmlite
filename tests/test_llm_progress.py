# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import types
import zipfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import lmlite._bridge


class TestLLMLoadingProgress:
    @pytest.fixture
    def loading(self, monkeypatch):
        import sys

        bar = MagicMock(n=0, bar_format="{desc}")

        def reset(total=None):
            bar.n = 0
            if total is not None:
                bar.total = total

        def update(amount):
            bar.n += amount

        bar.reset.side_effect = reset
        bar.update.side_effect = update
        bar.__enter__.return_value = bar
        monkeypatch.setattr("lmlite._session._loading_progress", MagicMock(return_value=bar))
        monkeypatch.setattr("lmlite._bridge.ensure_runtime", MagicMock())

        instance = MagicMock()
        instance.init = AsyncMock()
        js = types.ModuleType("js")
        js.lmLite = types.SimpleNamespace()
        js.lmLite.createRuntime = MagicMock(return_value=instance)
        js.lmLite.isModelCached = AsyncMock(return_value=False)
        js.lmLite.loadModelToCache = AsyncMock()
        monkeypatch.setitem(sys.modules, "js", js)

        ffi = types.ModuleType("pyodide.ffi")
        ffi.to_js = MagicMock(side_effect=lambda value: value)
        ffi.create_proxy = MagicMock(side_effect=lambda callback: MagicMock(side_effect=callback))
        monkeypatch.setitem(sys.modules, "pyodide.ffi", ffi)
        return bar, instance, js, ffi

    @pytest.mark.parametrize("return_full_text", [True, False])
    async def test_return_full_text_is_forwarded_to_js(self, loading, return_full_text):
        from lmlite import TextGenerator

        _, instance, js, ffi = loading
        await TextGenerator.create(
            generator_model="gpt2",
            return_full_text=return_full_text,
            auto_detect_local=False,
        )

        config = js.lmLite.createRuntime.call_args.args[0]
        assert config["return_full_text"] is return_full_text
        ffi.to_js.assert_called_once_with(config)
        instance.init.assert_awaited_once()

    @pytest.mark.parametrize("embedding_dtype", [None, "q8"])
    @pytest.mark.parametrize("embedding_backend", [None, "wasm", "webgpu"])
    async def test_embedder_settings_are_forwarded_to_js(self, loading, embedding_dtype, embedding_backend):
        from lmlite import Embedder

        _, instance, js, ffi = loading
        embedder = await Embedder.create(
            "all-MiniLM-L6-v2", dtype=embedding_dtype, backend=embedding_backend, auto_detect_local=False
        )

        config = js.lmLite.createRuntime.call_args.args[0]
        assert config["embedding_dtype"] == embedding_dtype
        assert config["embedding_backend"] == embedding_backend
        assert config["embedding_model"] == "all-MiniLM-L6-v2" and config["generator_model"] is None
        assert isinstance(embedder, Embedder)
        ffi.to_js.assert_called_once_with(config)
        instance.init.assert_awaited_once()

    async def test_embedder_native_backend_runs_the_whole_session(self, loading, monkeypatch):
        import lmlite._session

        native = MagicMock()
        native.NativeLLM.return_value.init = AsyncMock()
        monkeypatch.setattr(lmlite._session, "_native", lambda requested=False: native if requested else None)
        from lmlite import Embedder

        await Embedder.create("lmlite/tiny-bert", backend="native", dtype="q8", auto_detect_local=False)

        config = native.NativeLLM.call_args.args[0]
        assert config["backend"] == "native" and config["embedding_backend"] is None
        assert config["embedding_model"] == "lmlite/tiny-bert" and config["embedding_dtype"] == "q8"

    async def test_classifier_settings_are_forwarded_to_js(self, loading):
        from lmlite import Classifier

        _, _, js, _ = loading
        classifier = await Classifier.create(
            "acme/sentiment", backend="webgpu", dtype_fallbacks=["q8", "fp32"], auto_detect_local=False
        )

        config = js.lmLite.createRuntime.call_args.args[0]
        assert config["classification_model"] == "acme/sentiment" and config["generator_model"] is None
        assert config["backend"] == "webgpu" and config["dtype_fallbacks"] == ["q8", "fp32"] and config["dtype"] is None
        assert isinstance(classifier, Classifier)

    async def test_llm_create_refuses_an_embedding_or_classification_model(self, loading):
        from lmlite import TextGenerator

        for name in ("embedding_model", "classification_model"):
            with pytest.raises(
                TypeError, match=rf"no longer takes {name}.*Embedder\.create\(\) or Classifier\.create\(\)"
            ):
                await TextGenerator.create(**{name: "acme/model"}, auto_detect_local=False)

    def test_llm_has_no_embedding_or_classification_methods(self):
        from lmlite import TextGenerator

        assert not [name for name in ("embed", "classify", "similarity_search") if hasattr(TextGenerator, name)]

    @pytest.mark.parametrize("quiet", [False, True])
    async def test_quiet_loading_prints_nothing_and_shows_no_progress_bar(self, loading, tmp_path, capsys, quiet):
        from unittest.mock import patch

        from lmlite import TextGenerator

        _, _, js, _ = loading
        js.lmLite.getHostedModelBase = AsyncMock(return_value="https://example.test/models/")
        with patch("lmlite._session._loading_progress", wraps=lmlite._bridge._loading_progress) as progress:
            await TextGenerator.create(
                generator_model="gpt2",
                hosted_models_url="https://example.test/models/",
                local_models_path=str(tmp_path),
                quiet=quiet,
            )

        assert progress.call_args.kwargs == {"quiet": quiet}
        assert ("Using hosted files for Xenova/gpt2" in capsys.readouterr().out) is (not quiet)

    async def test_hosted_model_bypasses_zip_and_hub_revision_lookup(self, loading, tmp_path, monkeypatch):
        import sys

        from lmlite import TextGenerator

        _, instance, js, _ = loading
        monkeypatch.setattr(sys, "platform", "emscripten")
        js.lmLite.getHostedModelBase = AsyncMock(return_value="https://example.test/demo/models/")
        with patch("lmlite._session.model_zip_candidates") as candidates:
            await TextGenerator.create(generator_model="gpt2", local_models_path=str(tmp_path))

        candidates.assert_not_called()
        js.lmLite.isModelCached.assert_not_awaited()
        js.lmLite.loadModelToCache.assert_not_awaited()
        config = js.lmLite.createRuntime.call_args.args[0]
        assert config["hosted_model_base"] == "https://example.test/demo/models/"
        assert config["hosted_models"] == ["Xenova/gpt2"]
        instance.init.assert_awaited_once()

    async def test_explicit_hosted_url_and_nonhosted_model_fallback(self, loading, tmp_path):
        from lmlite._session import Session

        _, _, js, _ = loading
        js.lmLite.getHostedModelBase = AsyncMock(side_effect=["https://example.test/models/", None])
        await Session.create(
            generator_model="gpt2@main",
            embedding_model="acme/embed@v1",
            hosted_models_url="https://example.test/models/",
            local_models_path=str(tmp_path),
        )

        config = js.lmLite.createRuntime.call_args.args[0]
        assert config["hosted_models"] == ["Xenova/gpt2"]
        assert js.lmLite.getHostedModelBase.await_count == 2
        js.lmLite.isModelCached.assert_awaited_once_with("acme/embed@v1")

    async def test_hosted_manifest_error_is_not_silently_ignored(self, loading):
        from lmlite import TextGenerator

        bar, instance, js, _ = loading
        js.lmLite.getHostedModelBase = AsyncMock(side_effect=RuntimeError("manifest request failed"))
        with pytest.raises(RuntimeError, match="manifest request failed"):
            await TextGenerator.create(generator_model="gpt2", hosted_models_url="https://example.test/models/")

        instance.init.assert_not_awaited()
        bar.__exit__.assert_called_once()

    async def test_explicit_hosted_url_requires_current_runtime(self, loading):
        from lmlite import TextGenerator

        _, instance, _, _ = loading
        with pytest.raises(RuntimeError, match="JS runtime missing getHostedModelBase"):
            await TextGenerator.create(generator_model="gpt2", hosted_models_url="https://example.test/models/")

        instance.init.assert_not_awaited()

    async def test_download_updates_and_initialization_status(self, loading):
        from lmlite import TextGenerator

        bar, instance, _, _ = loading
        snapshots = []

        async def init(callback):
            callback("acme/model", "progress", "model.onnx", 10, 100)
            snapshots.append((bar.n, bar.total))
            callback("acme/model", "progress", "model.onnx", 40, 100)
            snapshots.append((bar.n, bar.total))
            callback("acme/model", "progress", "tokenizer.json", 2, 20)
            snapshots.append((bar.n, bar.total))
            callback("acme/model", "warming up", "", 0, 0)
            snapshots.append((bar.n, bar.total))

        instance.init.side_effect = init
        await TextGenerator.create(generator_model="acme/model", auto_detect_local=False)

        assert snapshots == [(10, 100), (40, 100), (2, 20), (2, 20)]
        assert (bar.n, bar.total) == (1, 1)
        assert "{percentage" in bar.bar_format
        assert bar.set_description.call_args.args == ("Models ready",)
        instance.init.call_args.args[0].destroy.assert_called_once()
        bar.__exit__.assert_called_once()

    async def test_progress_and_proxy_closed_on_failure(self, loading):
        from lmlite import TextGenerator

        bar, instance, _, _ = loading
        instance.init.side_effect = RuntimeError("WebGPU unavailable")

        with pytest.raises(RuntimeError, match="WebGPU unavailable"):
            await TextGenerator.create(generator_model="acme/model", auto_detect_local=False)

        instance.init.call_args.args[0].destroy.assert_called_once()
        bar.__exit__.assert_called_once()
        assert not any(call.args == ("Models ready",) for call in bar.set_description.call_args_list)

    async def test_xeus_callback_reports_download_progress(self, loading, monkeypatch):
        import sys

        from lmlite import TextGenerator

        bar, instance, _, _ = loading
        monkeypatch.setitem(sys.modules, "pyodide.ffi", None)
        pyjs = types.ModuleType("pyjs")
        pyjs.to_js = lambda value, **kwargs: value
        handle = MagicMock()
        pyjs.create_callable = MagicMock(side_effect=lambda value: (MagicMock(side_effect=value), handle))
        monkeypatch.setitem(sys.modules, "pyjs", pyjs)
        snapshots = []

        async def init(callback):
            handle.delete.assert_not_called()
            callback("acme/model", "progress", "model.onnx", 50, 100)
            snapshots.append((bar.n, bar.total))
            callback("acme/model", "warming up", "", 0, 0)
            assert bar.set_description.call_args.args == ("Warming up acme/model",)
            assert bar.bar_format == "{desc}"

        instance.init.side_effect = init
        await TextGenerator.create(generator_model="acme/model", auto_detect_local=False)

        assert snapshots == [(50, 100)]
        pyjs.create_callable.assert_called_once()
        assert instance.init.call_args.args[0] is not pyjs.create_callable.call_args.args[0]
        handle.delete.assert_called_once()
        assert bar.set_description.call_args.args == ("Models ready",)

    @pytest.mark.parametrize("failure_stage", ["create", "init", "callback"])
    async def test_xeus_callback_handle_closed_on_failure(self, loading, monkeypatch, failure_stage):
        import sys

        from lmlite import TextGenerator

        bar, instance, js, _ = loading
        monkeypatch.setitem(sys.modules, "pyodide.ffi", None)
        pyjs = types.ModuleType("pyjs")
        pyjs.to_js = lambda value, **kwargs: value
        handle = MagicMock()
        pyjs.create_callable = MagicMock(side_effect=lambda value: (MagicMock(side_effect=value), handle))
        monkeypatch.setitem(sys.modules, "pyjs", pyjs)
        error = RuntimeError("Loading failed")
        if failure_stage == "create":
            js.lmLite.createRuntime.side_effect = error
        elif failure_stage == "init":
            instance.init.side_effect = error
        else:
            bar.update.side_effect = error

            async def init(callback):
                callback("acme/model", "progress", "model.onnx", 50, 100)

            instance.init.side_effect = init

        with pytest.raises(RuntimeError, match="Loading failed"):
            await TextGenerator.create(generator_model="acme/model", auto_detect_local=False)

        handle.delete.assert_called_once()
        bar.__exit__.assert_called_once()
        assert not any(call.args == ("Models ready",) for call in bar.set_description.call_args_list)

    async def test_download_retry_resets_progress(self, loading):
        from lmlite import TextGenerator

        bar, instance, _, _ = loading
        snapshots = []

        async def init(callback):
            callback("acme/model", "progress", "model.onnx", 50, 100)
            callback("acme/model", "progress", "model.onnx", 5, 100)
            snapshots.append((bar.n, bar.total))

        instance.init.side_effect = init
        await TextGenerator.create(generator_model="acme/model", auto_detect_local=False)

        assert snapshots == [(5, 100)]
        assert all(call.args[0] >= 0 for call in bar.update.call_args_list)

    async def test_download_sets_widget_total_and_handles_late_size(self, loading):
        from lmlite import TextGenerator

        bar, instance, _, _ = loading

        async def init(callback):
            callback("acme/model", "progress", "model.onnx", 5, 0)
            callback("acme/model", "progress", "model.onnx", 20, 100)
            assert (bar.n, bar.total) == (20, 100)
            bar.reset.assert_any_call(total=100)
            callback("acme/model", "progress", "model.onnx", 100, 100)
            assert (bar.n, bar.total) == (100, 100)

        instance.init.side_effect = init
        await TextGenerator.create(generator_model="acme/model", auto_detect_local=False)

    async def test_zip_reads_update_in_chunks(self, loading, tmp_path):
        from lmlite import TextGenerator

        bar, _, js, _ = loading
        weights = b"x" * (1024 * 1024 + 7)
        with zipfile.ZipFile(tmp_path / "model-Xenova-gpt2@main.zip", "w") as archive:
            archive.writestr("Xenova/gpt2/onnx/model.onnx", weights)
            archive.writestr("Xenova/gpt2/../ignored", b"ignored")
            archive.writestr("Xenova/gpt2/onnx/", b"")

        await TextGenerator.create(generator_model="gpt2@main", local_models_path=str(tmp_path))

        assert [call.args[0] for call in bar.update.call_args_list] == [1024 * 1024, 7, 1]
        bar.reset.assert_any_call(total=len(weights))
        js.lmLite.loadModelToCache.assert_awaited_once_with("gpt2@main", {"onnx/model.onnx": weights})

    async def test_zip_files_are_cached_before_reading_next_file(self, loading, tmp_path, monkeypatch):
        from lmlite import TextGenerator

        bar, _, js, _ = loading
        zip_path = tmp_path / "model-Xenova-gpt2@main.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("Xenova/gpt2/config.json", "{}")
            archive.writestr("Xenova/gpt2/onnx/model.onnx", b"weights")

        events = []
        original_open = zipfile.ZipFile.open

        def open_member(archive, name, *args, **kwargs):
            events.append(("read", name))
            return original_open(archive, name, *args, **kwargs)

        async def cache_file(model, files):
            assert len(files) == 1
            filename, data = next(iter(files.items()))
            assert isinstance(data, bytearray)
            events.append(("cache", filename))
            assert bar.set_description.call_args.args == (f"Caching {model}: {filename}",)

        monkeypatch.setattr(zipfile.ZipFile, "open", open_member)
        js.lmLite.loadModelToCache.side_effect = cache_file

        await TextGenerator.create(generator_model="gpt2@main", local_models_path=str(tmp_path))

        assert events == [
            ("read", "Xenova/gpt2/config.json"),
            ("cache", "config.json"),
            ("read", "Xenova/gpt2/onnx/model.onnx"),
            ("cache", "onnx/model.onnx"),
        ]

    async def test_opening_status_is_visible_before_archive_access(self, loading, tmp_path, monkeypatch):
        from lmlite import TextGenerator

        bar, instance, _, _ = loading
        zip_path = tmp_path / "model-Xenova-gpt2@main.zip"
        zip_path.write_bytes(b"corrupt archive")

        def open_archive(*args, **kwargs):
            assert bar.set_description.call_args.args == ("Opening local archive for gpt2@main",)
            assert bar.bar_format == "{desc}"
            raise zipfile.BadZipFile("invalid archive")

        monkeypatch.setattr(zipfile, "ZipFile", open_archive)

        with pytest.raises(zipfile.BadZipFile, match="invalid archive"):
            await TextGenerator.create(generator_model="gpt2@main", local_models_path=str(tmp_path))

        instance.init.assert_not_awaited()
        bar.__exit__.assert_called_once()

    async def test_status_preserves_download_bytes_and_hides_counter(self, loading):
        from lmlite import TextGenerator

        bar, instance, _, _ = loading

        async def init(callback):
            callback("acme/model", "progress", "model.onnx", 100, 100)
            assert bar.bar_format is None
            callback("acme/model", "warming up", "", 0, 0)
            assert (bar.n, bar.total) == (100, 100)
            assert bar.bar_format == "{desc}"

        instance.init.side_effect = init
        await TextGenerator.create(generator_model="acme/model", auto_detect_local=False)

        assert (bar.n, bar.total) == (1, 1)

    async def test_cache_failure_stops_before_reading_next_file(self, loading, tmp_path):
        from lmlite import TextGenerator

        bar, instance, js, _ = loading
        with zipfile.ZipFile(tmp_path / "model-Xenova-gpt2@main.zip", "w") as archive:
            archive.writestr("config.json", "{}")
            archive.writestr("model.onnx", b"weights")
        js.lmLite.loadModelToCache.side_effect = RuntimeError("cache quota exceeded")

        with pytest.raises(RuntimeError, match="cache quota exceeded"):
            await TextGenerator.create(generator_model="gpt2@main", local_models_path=str(tmp_path))

        js.lmLite.loadModelToCache.assert_awaited_once()
        assert bar.n == 2
        instance.init.assert_not_awaited()
        bar.__exit__.assert_called_once()

    async def test_empty_zip(self, loading, tmp_path):
        from lmlite import TextGenerator

        bar, _, js, _ = loading
        with zipfile.ZipFile(tmp_path / "model-Xenova-gpt2@main.zip", "w") as archive:
            archive.writestr("Xenova/gpt2/", b"")

        await TextGenerator.create(generator_model="gpt2@main", local_models_path=str(tmp_path))

        bar.reset.assert_any_call(total=0)
        bar.update.assert_called_once_with(1)
        js.lmLite.loadModelToCache.assert_not_awaited()

    @pytest.mark.parametrize("cached", [False, True])
    async def test_no_zip_read_progress_without_injection(self, loading, tmp_path, cached):
        from lmlite import TextGenerator

        bar, _, js, _ = loading
        js.lmLite.isModelCached.return_value = cached
        if cached:
            with zipfile.ZipFile(tmp_path / "model-Xenova-gpt2@main.zip", "w") as archive:
                archive.writestr("config.json", "{}")

        await TextGenerator.create(generator_model="gpt2@main", local_models_path=str(tmp_path))

        bar.update.assert_called_once_with(1)
        js.lmLite.loadModelToCache.assert_not_awaited()
        assert not any(call.args[0].startswith("Reading") for call in bar.set_description.call_args_list)

    async def test_progress_callback_receives_loading_events(self, loading):
        from lmlite import TextGenerator

        _, instance, js, _ = loading

        async def init(callback):
            callback("Xenova/gpt2", "loading", "", 0, 0)
            callback("Xenova/gpt2", "progress", "onnx/model.onnx", 5, 10)
            callback("", "ready", "", 0, 0)

        instance.init.side_effect = init
        events = []
        await TextGenerator.create(generator_model="gpt2", auto_detect_local=False, progress_callback=events.append)

        assert [event["status"] for event in events] == ["loading", "progress", "ready"]
        assert events[1] == {
            "model": "Xenova/gpt2",
            "status": "progress",
            "file": "onnx/model.onnx",
            "loaded": 5,
            "total": 10,
        }
        assert "progress_callback" not in js.lmLite.createRuntime.call_args.args[0]

    async def test_progress_callback_receives_errors(self, loading):
        from lmlite import TextGenerator

        _, instance, _, _ = loading
        instance.init.side_effect = RuntimeError("Failed to load text-generation model")
        events = []
        with pytest.raises(RuntimeError, match="Failed to load"):
            await TextGenerator.create(generator_model="gpt2", auto_detect_local=False, progress_callback=events.append)

        assert events[-1]["status"] == "error"
        assert "Failed to load" in events[-1]["error"]
