// Microphone recording and WAV encoding and decoding.

// Sampling rate expected by Whisper and most Transformers.js speech recognition models.
const AUDIO_SAMPLING_RATE = 16000;

// Decode PCM or float WAV into mono Float32Array samples at samplingRate (mirrors _read_wav in pipeline.py).
function decodeWav(buffer, samplingRate = AUDIO_SAMPLING_RATE) {
  const view = new DataView(buffer);
  const tag = (offset) => String.fromCharCode(...new Uint8Array(buffer, offset, 4));
  if (buffer.byteLength < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') {
    throw new Error("Audio must be a WAV file when AudioContext is unavailable (e.g. in a notebook kernel).");
  }
  let format, channels, rate, width, data;
  for (let offset = 12; offset + 8 <= buffer.byteLength;) {
    const size = view.getUint32(offset + 4, true);
    if (tag(offset) === 'fmt ') {
      format = view.getUint16(offset + 8, true);
      channels = view.getUint16(offset + 10, true);
      rate = view.getUint32(offset + 12, true);
      width = view.getUint16(offset + 22, true) / 8;
      if (format === 0xFFFE) {
        format = view.getUint16(offset + 32, true);  // WAVE_FORMAT_EXTENSIBLE sub-format
      }
    } else if (tag(offset) === 'data') {
      data = { start: offset + 8, size: Math.min(size, buffer.byteLength - offset - 8) };
    }
    offset += 8 + size + (size % 2);
  }
  if (!format || !data) {
    throw new Error("Invalid WAV file: missing fmt or data chunk.");
  }
  const read = {
    '1:1': (o) => (view.getUint8(o) - 128) / 128,
    '1:2': (o) => view.getInt16(o, true) / 32768,
    '1:3': (o) => ((view.getUint8(o + 2) << 24 | view.getUint8(o + 1) << 16 | view.getUint8(o) << 8) >> 8) / 8388608,
    '1:4': (o) => view.getInt32(o, true) / 2147483648,
    '3:4': (o) => view.getFloat32(o, true),
    '3:8': (o) => view.getFloat64(o, true),
  }[`${format}:${width}`];
  if (!read) {
    throw new Error(`Unsupported WAV encoding (format ${format}, ${width * 8}-bit).`);
  }
  const frames = Math.floor(data.size / (width * channels));
  let samples = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) {
      sum += read(data.start + (i * channels + c) * width);
    }
    samples[i] = sum / channels;
  }
  if (rate !== samplingRate && frames > 1) {
    // Linear interpolation is sufficient for speech; resample offline for best quality.
    const count = Math.max(1, Math.round(frames * samplingRate / rate));
    const step = (frames - 1) / Math.max(1, count - 1);
    const resampled = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      const position = i * step;
      const left = Math.floor(position);
      const right = Math.min(left + 1, frames - 1);
      resampled[i] = samples[left] + (samples[right] - samples[left]) * (position - left);
    }
    samples = resampled;
  }
  return samples;
}

async function fetchWavSamples(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch audio from ${url}: ${response.status} ${response.statusText}`);
  }
  return decodeWav(await response.arrayBuffer());
}

// Main thread only: kernels run in Web Workers, which have no navigator.mediaDevices, so the recorder widget loads
// this file on the page too. What Whisper and most speech recognition models expect:
const RECORDING_RATE = 16000;

// A 16-bit PCM mono WAV file from float samples in [-1, 1].
function encodeWav(samples, sampleRate) {
  const bytes = new Uint8Array(44 + samples.length * 2);
  const view = new DataView(bytes.buffer);
  const text = (offset, value) => [...value].forEach((char, i) => view.setUint8(offset + i, char.charCodeAt(0)));
  text(0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, 'WAVE');
  text(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);  // PCM
  view.setUint16(22, 1, true);  // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, 'data');
  view.setUint32(40, samples.length * 2, true);
  samples.forEach((sample, i) => view.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, sample)) * 32767), true));
  return bytes;
}

// One channel from the channels of a recording. Averaging is best, but channels recorded in opposite polarity (some
// stereo inputs do) cancel to silence, and a dead channel halves the level, so when the average is clearly quieter
// than the loudest channel, use that one.
function mixChannels(channels) {
  if (channels.length === 1) {
    return channels[0];
  }
  const rms = (data) => Math.sqrt(data.reduce((sum, value) => sum + value * value, 0) / Math.max(1, data.length));
  const mix = new Float32Array(channels[0].length);
  for (const channel of channels) {
    channel.forEach((value, i) => { mix[i] += value / channels.length; });
  }
  const loudest = channels.reduce((best, channel) => (rms(channel) > rms(best) ? channel : best));
  return rms(mix) < 0.7 * rms(loudest) ? loudest : mix;
}

// Records the microphone and returns a 16 kHz mono WAV, which speech recognition pipelines take as bytes.
// After stop(), `info` describes the recording: seconds, peak (0 to 1, near 0 means silence), and the browser's
// channels, sampleRate and mimeType, with the `raw` option and the `gain` applied to it.
//
// By default the browser processes the microphone (echo cancellation, noise suppression, gain control). Any of
// them mixes the input to mono first, and a stereo input with opposite polarity in its channels mixes to exact
// silence. `start({raw: true})` turns all of them off, keeps the channels (mixChannels() deals with them) and, in
// place of the gain control, scales a quiet recording up to a peak of 0.9 (at most 20 times).
class AudioRecorder {
  constructor() {
    this.recorder = null;
    this.stream = null;
    this.chunks = [];
    this.info = null;
    this.raw = false;
  }

  get recording() {
    return this.recorder !== null;
  }

  async start({ raw = false } = {}) {
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      throw new Error('Recording needs a page on HTTPS or localhost, in a browser with MediaRecorder.');
    }
    if (this.recording) {
      throw new Error('Already recording.');
    }
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: raw
        ? { channelCount: { ideal: 2 }, echoCancellation: false, noiseSuppression: false, autoGainControl: false }
        : true,
    });
    this.raw = raw;
    this.chunks = [];
    this.recorder = new MediaRecorder(this.stream);
    this.recorder.ondataavailable = (event) => event.data.size && this.chunks.push(event.data);
    this.recorder.start();
  }

  // Stops and returns the recording as WAV bytes.
  async stop() {
    const { recorder, stream } = this;
    if (!recorder) {
      throw new Error('Not recording.');
    }
    const stopped = new Promise((resolve) => { recorder.onstop = resolve; });
    recorder.stop();
    await stopped;
    stream.getTracks().forEach((track) => track.stop());
    this.recorder = this.stream = null;
    // Browsers record WebM/Opus (Chrome, Firefox) or MP4/AAC (Safari); AudioContext decodes both.
    const context = new AudioContext();
    try {
      const decoded = await context.decodeAudioData(await new Blob(this.chunks, { type: recorder.mimeType }).arrayBuffer());
      // An offline context of the target rate resamples; the channels stay apart until mixChannels() has looked at them.
      const offline = new OfflineAudioContext(
        decoded.numberOfChannels, Math.max(1, Math.ceil(decoded.duration * RECORDING_RATE)), RECORDING_RATE);
      const source = offline.createBufferSource();
      source.buffer = decoded;
      source.connect(offline.destination);
      source.start();
      const rendered = await offline.startRendering();
      const mixed = mixChannels(Array.from({ length: rendered.numberOfChannels }, (_, i) => rendered.getChannelData(i)));
      const peak = mixed.reduce((max, value) => Math.max(max, Math.abs(value)), 0);
      const gain = this.raw && peak >= 0.005 ? Math.min(20, 0.9 / peak) : 1;
      this.info = {
        seconds: mixed.length / RECORDING_RATE,
        peak,
        channels: decoded.numberOfChannels,
        sampleRate: decoded.sampleRate,
        mimeType: recorder.mimeType,
        raw: this.raw,
        gain,
      };
      return encodeWav(gain === 1 ? mixed : mixed.map((value) => value * gain), RECORDING_RATE);
    } finally {
      this.chunks = [];
      await context.close();
    }
  }
}

export { decodeWav, fetchWavSamples, encodeWav, mixChannels, AudioRecorder };
