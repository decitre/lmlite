# Copyright 2026 Emmanuel Decitre
# SPDX-License-Identifier: Apache-2.0

import json
import types
from unittest.mock import AsyncMock, MagicMock

import pytest


def _wav_bytes(samples, rate=16000, channels=1, width=2):
    import io
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(rate)
        scale = 2 ** (8 * width - 1) - 1
        wav.writeframes(b"".join(int(s * scale).to_bytes(width, "little", signed=True) for s in samples))
    return buffer.getvalue()


class TestAudioInput:
    """Test the input normalization of the audio tasks."""

    async def test_audio_classification_decodes_wav_bytes_and_map_prepares_each_clip(self):
        from lmlite import SUPPORTED_TASKS, Pipeline

        llm = MagicMock()
        llm.js.runTask = AsyncMock(return_value=[{"label": "Violin", "score": 0.3}])
        pipe = Pipeline(llm, "audio-classification", "m")
        result = await pipe(_wav_bytes([0.0, 0.5, -0.5]), top_k=3)

        assert "audio-classification" in SUPPORTED_TASKS and result == [{"label": "Violin", "score": 0.3}]
        samples, options = llm.js.runTask.await_args.args
        assert samples == pytest.approx([0.0, 0.5, -0.5], abs=1e-4)
        assert json.loads(options) == {"top_k": 3}
        assert pipe._prepare([0.0, 0.25]) == [0.0, 0.25]

    async def test_asr_decodes_wav_bytes_to_samples(self):
        from lmlite import Pipeline

        llm = MagicMock()
        llm.js.runTask = AsyncMock(return_value={"text": "hello"})
        result = await Pipeline(llm, "automatic-speech-recognition", "m")(
            _wav_bytes([0.0, 0.5, -0.5]), return_timestamps=True
        )

        assert result == {"text": "hello"}
        samples, options = llm.js.runTask.await_args.args
        assert samples == pytest.approx([0.0, 0.5, -0.5], abs=1e-4)
        assert json.loads(options) == {"return_timestamps": True}

    def test_wav_file_stereo_and_resampling(self, tmp_path):
        from lmlite.pipeline import _audio_input

        path = tmp_path / "a.wav"
        # Stereo channels average to mono; 8 kHz is upsampled to 16 kHz.
        path.write_bytes(_wav_bytes([0.5, -0.5, 1.0, 0.0], rate=8000, channels=2))
        assert _audio_input(str(path)) == pytest.approx([0.0, 1 / 6, 1 / 3, 0.5], abs=1e-4)

    @pytest.mark.parametrize("width", [1, 3, 4])
    def test_wav_sample_widths(self, width):
        from lmlite.pipeline import _read_wav

        if width == 1:
            import io
            import wave

            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(1)
                wav.setframerate(16000)
                wav.writeframes(bytes([128, 192, 64]))
            data = buffer.getvalue()
        else:
            data = _wav_bytes([0.0, 0.5, -0.5], width=width)
        assert _read_wav(data) == pytest.approx([0.0, 0.5, -0.5], abs=1e-2)

    def test_urls_and_samples_pass_through(self):
        from lmlite.pipeline import _audio_input

        assert _audio_input("https://example.test/a.wav") == "https://example.test/a.wav"
        assert _audio_input((0, 1)) == [0.0, 1.0]

    def test_invalid_audio_reports_supported_inputs(self):
        from lmlite.pipeline import _audio_input

        with pytest.raises(FileNotFoundError, match="PCM WAV"):
            _audio_input("missing.wav")
        with pytest.raises(ValueError, match="PCM WAV"):
            _audio_input(b"not a wav file")


class TestSpeech:
    SAMPLES = [0.0, 0.5, -0.5, 1.0, -1.0, 2.0]  # the last is clipped

    @staticmethod
    def raw(values):
        import struct

        return struct.pack(f"<{len(values)}f", *values)

    def test_from_bytes_gives_numpy_float32_with_duration(self):
        np = pytest.importorskip("numpy")
        from lmlite import Speech

        speech = Speech._from_bytes(16000.0, self.raw(self.SAMPLES))

        assert isinstance(speech.samples, np.ndarray) and speech.samples.dtype == np.float32
        assert speech.samples.tolist() == self.SAMPLES and speech.sampling_rate == 16000
        assert speech.duration == pytest.approx(6 / 16000)
        assert repr(speech) == "Speech(duration=0.00s, sampling_rate=16000)"

    def test_without_numpy_samples_are_an_array(self, monkeypatch):
        import array
        import sys

        from lmlite import Speech

        monkeypatch.setitem(sys.modules, "numpy", None)
        speech = Speech._from_bytes(8000, self.raw(self.SAMPLES))

        assert isinstance(speech.samples, array.array) and list(speech.samples) == self.SAMPLES

    def test_to_wav_is_16_bit_mono_pcm_and_clips(self):
        import io
        import wave

        from lmlite import Speech

        data = Speech(self.SAMPLES, 16000).to_wav()

        with wave.open(io.BytesIO(data), "rb") as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, 16000, 6)
            import array

            pcm = array.array("h", wav.readframes(6))
        assert list(pcm) == [0, 16384, -16384, 32767, -32767, 32767]

    def test_notebook_display_is_an_audio_player(self):
        from lmlite import Speech

        html = Speech([0.0, 0.1], 16000)._repr_html_()

        assert html.startswith('<audio controls src="data:audio/wav;base64,UklGR')  # base64 of "RIFF"

    @pytest.mark.parametrize("task", ["text-to-speech", "text-to-audio"])
    async def test_pipeline_returns_speech_and_takes_one_text(self, task):
        from lmlite import Speech
        from lmlite.pipeline import Pipeline

        js = types.SimpleNamespace(runTask=AsyncMock(return_value=[16000, self.raw([0.25, -0.25])]))
        pipe = Pipeline(types.SimpleNamespace(js=js), task, "m")

        speech = await pipe("Hello", speaker="x")

        assert isinstance(speech, Speech) and list(speech.samples) == [0.25, -0.25] and speech.sampling_rate == 16000
        assert js.runTask.call_args.args == ("Hello", '{"speaker": "x"}')
        with pytest.raises(TypeError, match="takes one text"):
            await pipe(["a", "b"])

    async def test_map_wraps_each_result_in_speech(self):
        from lmlite import Speech
        from lmlite.pipeline import Pipeline

        async def run_tasks(items, batch_size, options, callback, continue_on_error):
            return {"results": [[16000, self.raw([0.5])] for _ in items], "errors": [], "cancelled": False}

        js = types.SimpleNamespace(runTasks=AsyncMock(side_effect=run_tasks))
        pipe = Pipeline(types.SimpleNamespace(js=js), "text-to-speech", "m")

        out = await pipe.map(["One.", "Two."])

        assert [type(item) for item in out] == [Speech, Speech]
