# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import json
import types
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestLLMPipeline:
    """Test the generic Transformers.js task pipeline interface."""

    async def test_pipeline_loads_task_model_with_shared_options(self, monkeypatch):
        import sys

        from lmlite import TextGenerator, Pipeline

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()
        mock_js_module = types.ModuleType("js")
        mock_js_module.lmLite = types.SimpleNamespace()
        mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
        mock_js_module.lmLite.isModelCached = AsyncMock(return_value=True)
        monkeypatch.setitem(sys.modules, "js", mock_js_module)

        with patch("lmlite._bridge.ensure_runtime"):
            pipe = await TextGenerator.pipeline("translation", model="opus-mt-en-fr", backend="webgpu", dtype="fp32")

        assert isinstance(pipe, Pipeline)
        assert (pipe.task, pipe.model) == ("translation", "opus-mt-en-fr")
        config = mock_js_module.lmLite.createRuntime.call_args.args[0]
        assert config["task"] == "translation"
        assert config["task_model"] == "opus-mt-en-fr"
        assert config["backend"] == "webgpu"
        assert config["dtype"] == "fp32"
        mock_js_module.lmLite.isModelCached.assert_awaited_once_with("opus-mt-en-fr")
        assert pipe.llm._models == ["opus-mt-en-fr"]

    async def test_image_size_is_forwarded_and_checked(self, monkeypatch):
        import sys

        from lmlite import pipeline

        mock_js_instance = MagicMock()
        mock_js_instance.init = AsyncMock()
        mock_js_module = types.ModuleType("js")
        mock_js_module.lmLite = types.SimpleNamespace()
        mock_js_module.lmLite.createRuntime = MagicMock(return_value=mock_js_instance)
        mock_js_module.lmLite.isModelCached = AsyncMock(return_value=True)
        monkeypatch.setitem(sys.modules, "js", mock_js_module)

        with patch("lmlite._bridge.ensure_runtime"):
            await pipeline("object-detection", model="detr-resnet-50", image_size=480)
            for bad in (0, -1, 1.5, True, "480"):
                with pytest.raises(ValueError, match="image_size must be a positive integer"):
                    await pipeline("object-detection", model="detr-resnet-50", image_size=bad)

        assert mock_js_module.lmLite.createRuntime.call_args.args[0]["image_size"] == 480
        assert mock_js_module.lmLite.createRuntime.call_count == 1  # the bad sizes were refused before loading

    async def test_unsupported_task_lists_supported_tasks(self):
        from lmlite import TextGenerator

        with pytest.raises(ValueError, match="Unsupported task 'image-to-text'.*zero-shot-classification"):
            await TextGenerator.pipeline("image-to-text", model="m")
        with pytest.raises(ValueError, match="requires a model"):
            await TextGenerator.pipeline("translation", model=None)
        with pytest.raises(TypeError, match="generator_model"):
            await TextGenerator.pipeline("translation", model="m", generator_model="gpt2")

    async def test_zero_shot_forwards_labels_as_json_options(self):
        from lmlite import Pipeline

        llm = MagicMock()
        output = {"sequence": "text", "labels": ["technology", "sports"], "scores": [0.9, 0.1]}
        llm.js.runTask = AsyncMock(return_value=output)
        pipe = Pipeline(llm, "zero-shot-classification", "m")

        result = await pipe("text", candidate_labels=["technology", "sports"], multi_label=False)

        assert result == output
        inputs, options = llm.js.runTask.await_args.args
        assert inputs == "text"
        assert json.loads(options) == {"candidate_labels": ["technology", "sports"], "multi_label": False}

    async def test_text_batches_are_sent_as_lists(self):
        from lmlite import Pipeline

        llm = MagicMock()
        llm.js.runTask = AsyncMock(return_value=[{"translation_text": "a"}, {"translation_text": "b"}])
        result = await Pipeline(llm, "translation", "m")(("Hello", "World"))

        assert result == [{"translation_text": "a"}, {"translation_text": "b"}]
        assert llm.js.runTask.await_args.args == (["Hello", "World"], "{}")

    async def test_dispose_and_export_delegate_to_llm(self):
        from lmlite import Pipeline

        llm = MagicMock()
        llm.dispose = AsyncMock()
        llm.export_models = AsyncMock()
        pipe = Pipeline(llm, "translation", "m")
        await pipe.dispose()
        await pipe.export_models()
        llm.dispose.assert_awaited_once_with()
        llm.export_models.assert_awaited_once_with()
        assert repr(pipe) == "Pipeline(task='translation', model='m')"


class TestPipelineMap:
    JPEG = b"\xff\xd8\xff\xe0" + b"0" * 8

    @staticmethod
    def pipeline(task="translation", bad=("bad",), cancel_after=None):
        """A Pipeline whose fake ``runTasks`` mirrors the JavaScript loop: batches, progress, per-input errors."""
        from lmlite.pipeline import Pipeline

        async def run_tasks(items, batch_size, options, callback, continue_on_error):
            results, errors = [], []
            for start in range(0, len(items), batch_size):
                batch = items[start : start + batch_size]
                for offset, item in enumerate(batch):
                    if item in bad and not continue_on_error:
                        raise RuntimeError(f"{task} failed: {item}")
                    results.append(None if item in bad else f"{item}|{options}")
                    if item in bad:
                        errors.append([start + offset, f"{task} failed: {item}"])
                callback(len(results), len(items))
                if cancel_after and len(results) >= cancel_after:
                    break
            return {"results": results, "errors": errors, "cancelled": len(results) < len(items)}

        js = types.SimpleNamespace(runTasks=AsyncMock(side_effect=run_tasks), cancel=AsyncMock(return_value=True))
        return Pipeline(types.SimpleNamespace(js=js, cancel=AsyncMock(return_value=True)), task, "m"), js

    async def test_results_follow_input_order_with_options_and_progress_per_batch(self):
        pipe, js = self.pipeline()
        progress = []

        out = await pipe.map(iter("abcde"), batch_size=2, progress_callback=lambda *a: progress.append(a), max_len=4)

        assert out == [f'{x}|{{"max_len": 4}}' for x in "abcde"]
        assert js.runTasks.call_args.args[:2] == (list("abcde"), 2)
        assert progress == [(2, 5), (4, 5), (5, 5)]  # ceil(5 / 2) calls

    async def test_on_error_raise_skip_and_return(self):
        pipe, _ = self.pipeline()

        with pytest.raises(RuntimeError, match="translation failed: bad"):
            await pipe.map(["a", "bad", "c"])
        skipped = await pipe.map(["a", "bad", "c"], on_error="skip")
        returned = await pipe.map(["a", "bad", "c"], on_error="return")

        assert [x.split("|")[0] for x in skipped] == ["a", "c"]
        assert returned[0].startswith("a") and returned[2].startswith("c")
        assert isinstance(returned[1], RuntimeError) and "bad" in str(returned[1])

    async def test_inputs_that_cannot_be_prepared_follow_on_error_and_count_as_done(self):
        pipe, js = self.pipeline("image-classification", bad=())
        progress = []

        with pytest.raises(ValueError, match="could not be decoded"):
            await pipe.map([self.JPEG, b"not an image"])
        js.runTasks.assert_not_awaited()
        out = await pipe.map(
            [b"not an image", self.JPEG, "missing.jpg"],
            on_error="return",
            progress_callback=lambda *a: progress.append(a),
        )

        assert isinstance(out[0], ValueError) and isinstance(out[2], FileNotFoundError)
        assert out[1].startswith(str(self.JPEG))
        assert js.runTasks.call_args.args[0] == [self.JPEG]  # only the valid input reaches JavaScript
        assert progress == [(3, 3)]  # the two that failed count as done
        assert await pipe.map([b"not an image"], on_error="skip") == []

    async def test_text_inputs_must_be_strings(self):
        pipe, _ = self.pipeline()

        with pytest.raises(TypeError, match="must be strings"):
            await pipe.map(["a", 3])

    async def test_cancel_returns_the_inputs_run_so_far_and_cancel_is_forwarded(self):
        pipe, _ = self.pipeline(cancel_after=2)

        out = await pipe.map("abcd", batch_size=2)

        assert [x.split("|")[0] for x in out] == ["a", "b"]
        assert await pipe.cancel() is True
        pipe.llm.cancel.assert_awaited_once()

    @pytest.mark.parametrize("batch_size", [0, -1, 1.5, True, "2"])
    async def test_batch_size_must_be_a_positive_integer(self, batch_size):
        pipe, js = self.pipeline()

        with pytest.raises(ValueError, match="batch_size"):
            await pipe.map(["a"], batch_size=batch_size)
        with pytest.raises(ValueError, match="on_error"):
            await pipe.map(["a"], on_error="ignore")
        js.runTasks.assert_not_awaited()

    async def test_empty_input_makes_no_javascript_call(self):
        pipe, js = self.pipeline()

        assert await pipe.map([]) == []
        js.runTasks.assert_not_awaited()


class TestImageInput:
    PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 8
    JPEG = b"\xff\xd8\xff\xe0" + b"0" * 8

    def test_encoded_bytes_urls_and_paths(self, tmp_path):
        from lmlite.pipeline import _image_input

        assert _image_input(self.JPEG) == self.JPEG
        assert _image_input(memoryview(bytearray(self.PNG))) == self.PNG
        assert _image_input(b"RIFF\x00\x00\x00\x00WEBPVP8 ") == b"RIFF\x00\x00\x00\x00WEBPVP8 "
        assert _image_input("https://example.test/a.jpg") == "https://example.test/a.jpg"
        path = tmp_path / "a.png"
        path.write_bytes(self.PNG)
        assert _image_input(str(path)) == self.PNG

    def test_numpy_array_is_sent_as_one_buffer_with_its_shape(self):
        np = pytest.importorskip("numpy")
        from lmlite.pipeline import _image_input

        pixels = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
        assert _image_input(pixels) == ["raw", pixels.tobytes(), 3, 2, 4]
        for bad in (pixels.astype(np.float32), pixels[:, :, :2], pixels[:, :, 0]):
            with pytest.raises(ValueError, match="uint8"):
                _image_input(bad)

    def test_pil_image_is_encoded_to_png(self):
        pil = pytest.importorskip("PIL.Image")
        from lmlite.pipeline import _image_input

        assert _image_input(pil.new("RGB", (2, 2)))[:8] == self.PNG[:8]

    def test_invalid_inputs(self):
        from lmlite.pipeline import _image_input

        with pytest.raises(ValueError, match="could not be decoded"):
            _image_input(b"not an image")
        with pytest.raises(FileNotFoundError, match="Image file not found"):
            _image_input("missing.jpg")
        with pytest.raises(TypeError):
            _image_input(3)

    async def test_pipeline_sends_bytes_and_batches_once(self, monkeypatch):
        from lmlite.pipeline import Pipeline

        js = types.SimpleNamespace(runTask=AsyncMock(return_value=[]))
        pipe = Pipeline(types.SimpleNamespace(js=js), "image-classification", "m")

        await pipe(self.JPEG, top_k=1)
        assert js.runTask.call_args.args == (self.JPEG, '{"top_k": 1}')
        await pipe([self.JPEG, self.PNG, "https://example.test/a.jpg"])
        assert js.runTask.call_args.args[0] == [self.JPEG, self.PNG, "https://example.test/a.jpg"]


class TestImageOutputs:
    PNG = b"\x89PNG\r\n\x1a\n" + b"data"

    @staticmethod
    def packed(structure, *buffers):
        return [json.dumps(structure), *buffers]

    def test_images_come_back_as_png_bytes_in_the_structure_the_task_returned(self):
        from lmlite.pipeline import _unpack_images

        result = self.packed(
            [
                {"label": "cat", "score": 0.9, "mask": {"$buffer": 0, "width": 2, "height": 1, "channels": 1}},
                {"label": "sky", "score": None, "mask": {"$buffer": 1, "width": 2, "height": 1, "channels": 1}},
            ],
            self.PNG,
            self.PNG + b"2",
        )

        assert _unpack_images(result) == [
            {"label": "cat", "score": 0.9, "mask": self.PNG},
            {"label": "sky", "score": None, "mask": self.PNG + b"2"},
        ]

    def test_as_array_gives_uint8_pixels_of_the_right_shape(self):
        np = pytest.importorskip("numpy")
        from lmlite.pipeline import _unpack_images

        pixels = bytes(range(12))
        result = self.packed({"$buffer": 0, "width": 2, "height": 2, "channels": 3}, pixels)

        array = _unpack_images(result, as_array=True)

        assert array.dtype == np.uint8 and array.shape == (2, 2, 3) and array[1, 0].tolist() == [6, 7, 8]
        assert array.flags.writeable

    def test_a_depth_tensor_is_a_float32_array_or_nested_lists_without_numpy(self, monkeypatch):
        import struct
        import sys

        from lmlite.pipeline import _unpack_images

        values = struct.pack("<6f", 0, 0.5, 1, 1.5, 2, 2.5)
        result = self.packed(
            {
                "depth": {"$buffer": 1, "width": 3, "height": 2, "channels": 1},
                "predicted_depth": {"$buffer": 0, "dtype": "float32", "shape": [2, 3]},
            },
            values,
            self.PNG,
        )

        with_numpy = pytest.importorskip("numpy")
        unpacked = _unpack_images(result)
        assert unpacked["depth"] == self.PNG and unpacked["predicted_depth"].dtype == with_numpy.float32
        assert unpacked["predicted_depth"].shape == (2, 3)

        monkeypatch.setitem(sys.modules, "numpy", None)
        assert _unpack_images(result)["predicted_depth"] == [[0.0, 0.5, 1.0], [1.5, 2.0, 2.5]]
        with pytest.raises(ModuleNotFoundError, match="as_array needs NumPy"):
            _unpack_images(result, as_array=True)

    @pytest.mark.parametrize("task", ["background-removal", "image-to-image"])
    async def test_pipeline_returns_png_bytes_and_forwards_as_array_as_an_option(self, task):
        from lmlite.pipeline import Pipeline

        js = types.SimpleNamespace(
            runTask=AsyncMock(
                return_value=self.packed({"$buffer": 0, "width": 1, "height": 1, "channels": 4}, self.PNG)
            )
        )
        pipe = Pipeline(types.SimpleNamespace(js=js), task, "m")
        jpeg = b"\xff\xd8\xff\xe0" + b"0" * 8

        assert await pipe(jpeg) == self.PNG
        assert js.runTask.call_args.args == (jpeg, "{}")
        await pipe(jpeg, as_array=False)
        assert json.loads(js.runTask.call_args.args[1]) == {"as_array": False}

    async def test_pipeline_returns_arrays_on_request(self):
        np = pytest.importorskip("numpy")
        from lmlite.pipeline import Pipeline

        js = types.SimpleNamespace(
            runTask=AsyncMock(
                return_value=self.packed({"$buffer": 0, "width": 1, "height": 2, "channels": 4}, bytes(8))
            )
        )
        pipe = Pipeline(types.SimpleNamespace(js=js), "background-removal", "m")

        out = await pipe(b"\xff\xd8\xff\xe0" + b"0" * 8, as_array=True)

        assert out.shape == (2, 1, 4) and out.dtype == np.uint8
        assert json.loads(js.runTask.call_args.args[1]) == {"as_array": True}

    async def test_map_unpacks_each_result(self):
        from lmlite.pipeline import Pipeline

        async def run_tasks(items, batch_size, options, callback, continue_on_error):
            result = self.packed({"$buffer": 0, "width": 1, "height": 1, "channels": 4}, self.PNG)
            return {"results": [result for _ in items], "errors": [], "cancelled": False}

        js = types.SimpleNamespace(runTasks=AsyncMock(side_effect=run_tasks))
        pipe = Pipeline(types.SimpleNamespace(js=js), "image-to-image", "m")
        jpeg = b"\xff\xd8\xff\xe0" + b"0" * 8

        assert await pipe.map([jpeg, jpeg]) == [self.PNG, self.PNG]

    def test_all_four_tasks_are_supported_with_image_inputs(self):
        from lmlite import SUPPORTED_TASKS
        from lmlite.pipeline import IMAGE_OUTPUT_TASKS, IMAGE_TASKS

        assert set(IMAGE_OUTPUT_TASKS) == {
            "background-removal",
            "depth-estimation",
            "image-segmentation",
            "image-to-image",
        }
        assert set(IMAGE_OUTPUT_TASKS) <= set(IMAGE_TASKS) and set(IMAGE_TASKS) <= set(SUPPORTED_TASKS)
