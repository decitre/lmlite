import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import './index.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());
vi.mock('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs', async () => (await import('./test-support.js')).ortMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const { BrowserRuntime } = globalThis.lmLite;

describe('runTasks', () => {
  const upper = (items) => items.map((text) => ({ translation_text: text.toUpperCase() }));

  function translator(taskPipeline) {
    const llm = new BrowserRuntime({ task: 'translation' });
    llm.taskPipeline = vi.fn(taskPipeline);
    return llm;
  }

  it('runs batches, reports progress after each one and keeps the order', async () => {
    const llm = translator(async (items) => upper([items].flat()));
    const progress = vi.fn();

    const { results, errors, cancelled } = await llm.runTasks(['a', 'b', 'c', 'd', 'e'], 2, '{"max_new_tokens": 4}', progress);

    expect(results.map((r) => r.translation_text)).toEqual(['A', 'B', 'C', 'D', 'E']);
    expect([errors, cancelled]).toEqual([[], false]);
    expect(llm.taskPipeline.mock.calls.map((call) => call[0])).toEqual([['a', 'b'], ['c', 'd'], ['e']]);
    expect(llm.taskPipeline).toHaveBeenCalledWith(['a', 'b'], { max_new_tokens: 4 });
    expect(progress.mock.calls).toEqual([[2, 5], [4, 5], [5, 5]]);  // ceil(5 / 2) calls
  });

  it('gives each batch its own copy of the options', async () => {
    const llm = new BrowserRuntime({ task: 'zero-shot-classification' });
    llm.taskPipeline = vi.fn(async (items) => items.map((sequence) => ({ sequence })));

    await llm.runTasks(['a', 'b'], 1, { candidate_labels: ['x', 'y'] });

    expect(llm.taskPipeline.mock.calls.map((call) => call[1])).toEqual([['x', 'y'], ['x', 'y']]);  // not consumed by the first
  });

  it('throws the first error unless asked to continue', async () => {
    const llm = translator(async (items) => {
      if (items.includes('bad')) { throw new Error('undecodable'); }
      return upper(items);
    });

    await expect(llm.runTasks(['a', 'bad', 'c'], 2)).rejects.toThrow('translation failed: undecodable');
    expect(llm._batchRun).toBeNull();  // the instance stays usable
    expect((await llm.runTasks(['a'], 2)).results).toHaveLength(1);
  });

  it('retries a failed batch input by input and reports the bad ones', async () => {
    const llm = translator(async (items) => {
      if (items.includes('bad')) { throw new Error('undecodable'); }
      return upper(items);
    });
    const progress = vi.fn();

    const { results, errors } = await llm.runTasks(['a', 'bad', 'c', 'd'], 3, {}, progress, true);

    expect(results).toEqual([{ translation_text: 'A' }, null, { translation_text: 'C' }, { translation_text: 'D' }]);
    expect(errors).toEqual([[1, 'translation failed: undecodable']]);
    expect(progress.mock.calls).toEqual([[3, 4], [4, 4]]);
  });

  it('runs speech recognition one clip per call', async () => {
    const llm = new BrowserRuntime({ task: 'automatic-speech-recognition' });
    llm.taskPipeline = vi.fn(async (clip) => ({ text: String(clip.length) }));

    const { results } = await llm.runTasks([new Float32Array(3), new Float32Array(5)], 8);

    expect(results).toEqual([{ text: '3' }, { text: '5' }]);
    expect(llm.taskPipeline).toHaveBeenCalledTimes(2);
  });

  it('stops after the current batch on cancel() and stays usable', async () => {
    const llm = translator(async (items) => upper([items].flat()));
    const progress = vi.fn(() => { llm.cancel(); });

    const run = await llm.runTasks(['a', 'b', 'c', 'd'], 2, {}, progress);

    expect(run.cancelled).toBe(true);
    expect(run.results.map((r) => r.translation_text)).toEqual(['A', 'B']);
    expect(await llm.cancel()).toBe(false);  // nothing is running now
    expect((await llm.runTasks(['x'], 2)).cancelled).toBe(false);
  });

  it('refuses a second run while one is active and rejects results of the wrong length', async () => {
    let release;
    const llm = translator(() => new Promise((resolve) => { release = () => resolve(upper(['a'])); }));
    const first = llm.runTasks(['a'], 1);
    await Promise.resolve();

    await expect(llm.runTasks(['b'], 1)).rejects.toThrow('Another map() is running');
    release();
    await first;

    const short = translator(async () => []);
    await expect(short.runTasks(['a', 'b'], 2)).rejects.toThrow('returned 0 results for 2 inputs');
  });
});

describe('speech tasks', () => {
  it.each(['text-to-speech', 'text-to-audio'])('%s returns the sampling rate and the samples as one byte buffer', async (task) => {
    const llm = new BrowserRuntime({ task });
    const audio = new Float32Array([0.5, -0.25, 1]);
    llm.taskPipeline = vi.fn(async () => ({ audio, sampling_rate: 16000 }));

    const [rate, bytes] = await llm.runTask('Hello', '{"speaker": "x"}');

    expect(llm.taskPipeline).toHaveBeenCalledWith('Hello', { speaker: 'x' });
    expect(rate).toBe(16000);
    expect(bytes).toBeInstanceOf(Uint8Array);
    expect([...new Float32Array(bytes.buffer)]).toEqual([0.5, -0.25, 1]);
  });

  it('copies the samples of an audio view into its own buffer', async () => {
    const llm = new BrowserRuntime({ task: 'text-to-speech' });
    const shared = new Float32Array([9, 1, 2, 9]);
    llm.taskPipeline = vi.fn(async () => ({ audio: shared.subarray(1, 3), sampling_rate: 8000 }));

    const [, bytes] = await llm.runTask('Hi');

    expect(bytes.byteLength).toBe(8);
    expect([...new Float32Array(bytes.buffer)]).toEqual([1, 2]);
  });

  it('runs one text per call in runTasks', async () => {
    const llm = new BrowserRuntime({ task: 'text-to-speech' });
    llm.taskPipeline = vi.fn(async (text) => ({ audio: new Float32Array(text.length), sampling_rate: 16000 }));

    const { results } = await llm.runTasks(['One.', 'Three'], 8);

    expect(llm.taskPipeline.mock.calls.map((call) => call[0])).toEqual(['One.', 'Three']);
    expect(results.map(([rate, bytes]) => [rate, bytes.byteLength / 4])).toEqual([[16000, 4], [16000, 5]]);
  });
});

describe('image output tasks', () => {
  // Like Transformers.js's RawImage: pixels, a size, and toBlob() for a PNG.
  const image = (width, height, channels, fill = 7) => ({
    width, height, channels, data: new Uint8ClampedArray(width * height * channels).fill(fill),
    toBlob: vi.fn(async () => new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47, width, height])])),
  });
  const tensor = (rows, columns) => ({
    dims: [rows, columns], ort_tensor: {}, data: Float32Array.from({ length: rows * columns }, (_, i) => i / 2),
  });
  const unpack = ([structure, ...buffers]) => ({ structure: JSON.parse(structure), buffers });

  function pipe(task, output) {
    const llm = new BrowserRuntime({ task });
    llm.taskPipeline = vi.fn(async () => output);
    return llm;
  }

  it('returns an image as one PNG buffer with its description', async () => {
    const llm = pipe('background-removal', image(3, 2, 4));

    const { structure, buffers } = unpack(await llm.runTask('https://example.test/a.jpg', '{}'));

    expect(structure).toEqual({ $buffer: 0, width: 3, height: 2, channels: 4 });
    expect([...buffers[0]]).toEqual([0x89, 0x50, 0x4e, 0x47, 3, 2]);
    expect(buffers).toHaveLength(1);
  });

  it('returns the raw pixels with as_array, and does not pass that option to Transformers.js', async () => {
    const llm = pipe('image-to-image', image(2, 2, 3, 9));

    const { buffers } = unpack(await llm.runTask('https://example.test/a.jpg', '{"as_array": true, "other": 1}'));

    expect([...buffers[0]]).toEqual(new Array(12).fill(9));
    expect(llm.taskPipeline.mock.calls[0][1]).toEqual({ other: 1 });
  });

  it('packs a depth map as an image plus a float32 tensor', async () => {
    const llm = pipe('depth-estimation', { predicted_depth: tensor(2, 3), depth: image(3, 2, 1) });

    const { structure, buffers } = unpack(await llm.runTask('https://example.test/a.jpg', '{}'));

    // Each description points at its buffer, whatever the order the buffers were made in.
    const { predicted_depth: depth, depth: map } = structure;
    expect([depth.dtype, depth.shape, map.width, map.height, map.channels]).toEqual(['float32', [2, 3], 3, 2, 1]);
    expect(new Set([depth.$buffer, map.$buffer])).toEqual(new Set([0, 1]));
    expect([...new Float32Array(buffers[depth.$buffer].buffer)]).toEqual([0, 0.5, 1, 1.5, 2, 2.5]);
    expect([...buffers[map.$buffer]]).toEqual([0x89, 0x50, 0x4e, 0x47, 3, 2]);
  });

  it('packs every segment of a segmentation with its label and score', async () => {
    const llm = pipe('image-segmentation', [
      { label: 'cat', score: 0.9, mask: image(2, 2, 1) },
      { label: 'sky', score: null, mask: image(2, 2, 1) },
    ]);

    const { structure, buffers } = unpack(await llm.runTask('https://example.test/a.jpg', '{}'));

    expect(structure).toEqual([
      { label: 'cat', score: 0.9, mask: { $buffer: 0, width: 2, height: 2, channels: 1 } },
      { label: 'sky', score: null, mask: { $buffer: 1, width: 2, height: 2, channels: 1 } },
    ]);
    expect(buffers).toHaveLength(2);
  });

  it('handles a batch of images as a list of results', async () => {
    const llm = pipe('background-removal', [image(1, 1, 4), image(2, 1, 4)]);

    const { structure } = unpack(await llm.runTask([new Uint8Array([1]), new Uint8Array([2])], '{}'));

    expect(structure.map((item) => item.width)).toEqual([1, 2]);
  });

  it('runs one image per call in runTasks', async () => {
    const llm = pipe('image-to-image', image(1, 1, 3));

    const { results } = await llm.runTasks(['https://example.test/a.jpg', 'https://example.test/b.jpg'], 8);

    expect(llm.taskPipeline).toHaveBeenCalledTimes(2);
    expect(results.map(([structure]) => JSON.parse(structure).width)).toEqual([1, 1]);
  });
});

describe('BrowserRuntime task pipelines', () => {
  it('loads a supported task with the shared backend, dtype and hosted options', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    const taskPipeline = vi.fn();
    pipeline.mockReset();
    pipeline.mockResolvedValue(taskPipeline);
    const llm = new BrowserRuntime({
      task: 'translation',
      task_model: 'opus-mt-en-fr',
      backend: 'webgpu',
      dtype: 'fp32',
      hosted_model_base: 'https://example.test/models/',
      hosted_models: ['Xenova/opus-mt-en-fr'],
    });

    await llm.init();

    expect(pipeline).toHaveBeenCalledTimes(1);
    expect(pipeline).toHaveBeenCalledWith('translation', 'Xenova/opus-mt-en-fr',
      expect.objectContaining({ device: 'webgpu', dtype: 'fp32', local_files_only: true }));
    expect(llm.taskPipeline).toBe(taskPipeline);
  });

  it('rejects unsupported tasks and missing models before loading', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockReset();
    await expect(new BrowserRuntime({ task: 'image-to-text', task_model: 'm' }).init())
      .rejects.toThrow("Unsupported task 'image-to-text'. Supported pipeline tasks are: zero-shot-classification");
    await expect(new BrowserRuntime({ task: 'translation' }).init()).rejects.toThrow("requires a model");
    expect(pipeline).not.toHaveBeenCalled();
  });

  it('reports the task and model when loading fails', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockReset();
    pipeline.mockRejectedValue(new Error('Unsupported model type: foo'));
    await expect(new BrowserRuntime({ task: 'translation', task_model: 'org/foo' }).init())
      .rejects.toThrow("Failed to load translation model 'org/foo': Unsupported model type: foo");
  });

  it('passes candidate_labels positionally for zero-shot classification', async () => {
    const llm = new BrowserRuntime({ task: 'zero-shot-classification' });
    const output = { sequence: 'text', labels: ['technology', 'sports'], scores: [0.9, 0.1] };
    llm.taskPipeline = vi.fn(async () => output);

    const result = await llm.runTask('text', JSON.stringify({ candidate_labels: ['technology', 'sports'], multi_label: true }));

    expect(llm.taskPipeline).toHaveBeenCalledWith('text', ['technology', 'sports'], { multi_label: true });
    expect(result).toBe(output);
    await expect(llm.runTask('text', '{}')).rejects.toThrow('requires candidate_labels');
  });

  it('passes candidate_labels positionally for zero-shot image classification', async () => {
    const llm = new BrowserRuntime({ task: 'zero-shot-image-classification' });
    llm.taskPipeline = vi.fn(async () => [{ label: 'food', score: 1 }]);

    await llm.runTask('https://example.test/a.jpg', JSON.stringify({ candidate_labels: ['food', 'face'] }));

    expect(llm.taskPipeline).toHaveBeenCalledWith({ url: 'https://example.test/a.jpg' }, ['food', 'face'], {});
    await expect(llm.runTask('https://example.test/a.jpg', '{}')).rejects.toThrow('requires candidate_labels');
  });

  it('decodes encoded bytes, raw pixels and batches into RawImage inputs', async () => {
    const llm = new BrowserRuntime({ task: 'object-detection' });
    llm.taskPipeline = vi.fn(async () => []);
    const bytes = new Uint8Array([1, 2, 3]);

    await llm.runTask(bytes, '{"threshold": 0.5, "percentage": false}');
    expect(llm.taskPipeline.mock.calls[0][0].blob).toBeInstanceOf(Blob);
    expect(llm.taskPipeline.mock.calls[0][1]).toEqual({ threshold: 0.5, percentage: false });

    await llm.runTask(['raw', new Uint8Array(24), 3, 2, 4]);
    expect(llm.taskPipeline.mock.calls[1][0]).toMatchObject({ width: 3, height: 2, channels: 4 });

    await llm.runTask([bytes, 'https://example.test/a.jpg']);
    expect(llm.taskPipeline.mock.calls[2][0]).toHaveLength(2);
  });

  it('reports undecodable image bytes', async () => {
    const { RawImage } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    RawImage.fromBlob.mockRejectedValueOnce(new Error('bad data'));
    const llm = new BrowserRuntime({ task: 'image-classification' });
    llm.taskPipeline = vi.fn();

    await expect(llm.runTask(new Uint8Array([0]))).rejects.toThrow('The image could not be decoded: bad data');
    expect(llm.taskPipeline).not.toHaveBeenCalled();
  });

  it('returns one plain vector per image for image feature extraction', async () => {
    const llm = new BrowserRuntime({ task: 'image-feature-extraction' });
    // [images, tokens, dim] without pooling: keep the first token; [images, dim] when pooled.
    llm.taskPipeline = vi.fn(async (inputs, options) => ({
      tolist: () => {
        const vectors = [[0.5, 1.5], [2, 3]].slice(0, Array.isArray(inputs) ? 2 : 1);
        return options.pool ? vectors : vectors.map(vector => [vector, [9, 9]]);
      },
    }));

    expect(await llm.runTask('https://example.test/a.jpg')).toEqual([0.5, 1.5]);
    expect(await llm.runTask(['https://example.test/a.jpg', 'https://example.test/b.jpg'])).toEqual([[0.5, 1.5], [2, 3]]);
    expect(await llm.runTask('https://example.test/a.jpg', '{"pool": true}')).toEqual([0.5, 1.5]);
  });

  it('unwraps a single translation and keeps batched results', async () => {
    const llm = new BrowserRuntime({ task: 'translation' });
    llm.taskPipeline = vi.fn(async (inputs) => [inputs].flat().map(text => ({ translation_text: `fr:${text}` })));

    expect(await llm.runTask('Hello', '{"max_new_tokens": 8}')).toEqual({ translation_text: 'fr:Hello' });
    expect(llm.taskPipeline).toHaveBeenCalledWith('Hello', { max_new_tokens: 8 });
    expect(await llm.runTask(['a', 'b'])).toEqual([{ translation_text: 'fr:a' }, { translation_text: 'fr:b' }]);
  });

  it('converts raw audio samples to Float32Array and keeps URLs', async () => {
    const llm = new BrowserRuntime({ task: 'automatic-speech-recognition' });
    llm.taskPipeline = vi.fn(async () => ({ text: 'hello' }));

    await llm.runTask([0, 0.5, -0.5], '{"return_timestamps": true}');
    const [audio, options] = llm.taskPipeline.mock.calls[0];
    expect(audio).toBeInstanceOf(Float32Array);
    expect(Array.from(audio)).toEqual([0, 0.5, -0.5]);
    expect(options).toEqual({ return_timestamps: true });

    vi.stubGlobal('AudioContext', class {});
    await llm.runTask('https://example.test/a.wav');
    expect(llm.taskPipeline.mock.calls[1][0]).toBe('https://example.test/a.wav');
    vi.unstubAllGlobals();
  });

  it('gives audio classification the same audio input as speech recognition, one clip per call', async () => {
    const llm = new BrowserRuntime({ task: 'audio-classification' });
    llm.taskPipeline = vi.fn(async (clip) => [{ label: 'Violin', score: clip.length / 10 }]);

    expect(await llm.runTask([0, 0.5, -0.5], '{"top_k": 3}')).toEqual([{ label: 'Violin', score: 0.3 }]);
    const [audio, options] = llm.taskPipeline.mock.calls[0];
    expect(audio).toBeInstanceOf(Float32Array);
    expect(options).toEqual({ top_k: 3 });

    const { results } = await llm.runTasks([new Float32Array(2), new Float32Array(4)], 8);
    expect(results).toEqual([[{ label: 'Violin', score: 0.2 }], [{ label: 'Violin', score: 0.4 }]]);
    expect(llm.taskPipeline).toHaveBeenCalledTimes(3);
  });

  it('fetches and decodes WAV URLs when AudioContext is unavailable (kernel workers)', async () => {
    // 8 kHz stereo 16-bit PCM: frames (0.5, -0.5) and (1.0, 0.0) average to 0 and 0.5.
    const pcm = [16384, -16384, 32767, 0];
    const buffer = new ArrayBuffer(44 + pcm.length * 2);
    const view = new DataView(buffer);
    const ascii = (offset, text) => [...text].forEach((ch, i) => view.setUint8(offset + i, ch.charCodeAt(0)));
    ascii(0, 'RIFF'); view.setUint32(4, buffer.byteLength - 8, true); ascii(8, 'WAVE');
    ascii(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 2, true);
    view.setUint32(24, 8000, true); view.setUint32(28, 32000, true); view.setUint16(32, 4, true); view.setUint16(34, 16, true);
    ascii(36, 'data'); view.setUint32(40, pcm.length * 2, true);
    pcm.forEach((value, i) => view.setInt16(44 + i * 2, value, true));
    const fetch = vi.fn(async () => new Response(buffer));
    vi.stubGlobal('fetch', fetch);
    const llm = new BrowserRuntime({ task: 'automatic-speech-recognition' });
    llm.taskPipeline = vi.fn(async () => ({ text: 'hello' }));

    try {
      await llm.runTask('https://example.test/a.wav');
      expect(fetch).toHaveBeenCalledWith('https://example.test/a.wav');
      const audio = llm.taskPipeline.mock.calls[0][0];
      expect(audio).toBeInstanceOf(Float32Array);
      expect(Array.from(audio).map(x => Number(x.toFixed(3)))).toEqual([0, 0.167, 0.333, 0.5]);

      fetch.mockResolvedValueOnce(new Response('ID3 mp3 data'));
      await expect(llm.runTask('https://example.test/a.mp3')).rejects.toThrow('Audio must be a WAV file');
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it('wraps inference errors and rejects calls without a loaded pipeline', async () => {
    const llm = new BrowserRuntime({ task: 'translation' });
    await expect(llm.runTask('Hello')).rejects.toThrow('translation pipeline not initialized');
    await expect(new BrowserRuntime({}).runTask('Hello')).rejects.toThrow('No pipeline task configured');
    llm.taskPipeline = vi.fn(async () => { throw new Error('out of memory'); });
    await expect(llm.runTask('Hello')).rejects.toThrow('translation failed: out of memory');
  });

  it('disposes the task pipeline', async () => {
    const llm = new BrowserRuntime({ task: 'translation' });
    const taskPipeline = { dispose: vi.fn(async () => {}) };
    llm.taskPipeline = taskPipeline;
    await llm.dispose();
    expect(taskPipeline.dispose).toHaveBeenCalledTimes(1);
    expect(llm.taskPipeline).toBeNull();
  });
});
