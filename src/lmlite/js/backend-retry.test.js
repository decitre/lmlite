import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import './index.js';

// The copy of Transformers.js that is imported after a WebGPU run failed: the same mock, counted.
const freshLoads = vi.hoisted(() => ({ count: 0 }));
vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2?fresh=1', async () => {
  freshLoads.count += 1;
  return await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
});

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

vi.mock('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs', async () => (await import('./test-support.js')).ortMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const { BrowserRuntime, loadOnnxModel } = globalThis.lmLite;

describe('WebGPU failures and memory', () => {
  describe('image_size', () => {
    const load = async (processor, config = {}) => {
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockReset();
      const detector = Object.assign(vi.fn(async () => []), { processor });
      pipeline.mockResolvedValue(detector);
      const runtime = new BrowserRuntime({ task: 'object-detection', task_model: 'org/d', ...config });
      await runtime.init();
      return detector;
    };

    it('sets the shorter side, and keeps the ratio of the longest edge', async () => {
      const detector = await load({ size: { shortest_edge: 800, longest_edge: 1333 } }, { image_size: 480 });
      expect(detector.processor.size).toEqual({ shortest_edge: 480, longest_edge: 800 });
    });

    it('finds the processor inside the pipeline\'s image processor', async () => {
      const detector = await load({ image_processor: { size: { shortest_edge: 256 } } }, { image_size: 128 });
      expect(detector.processor.image_processor.size).toEqual({ shortest_edge: 128 });
    });

    it('leaves the size of the model alone without the option', async () => {
      const detector = await load({ size: { shortest_edge: 800, longest_edge: 1333 } });
      expect(detector.processor.size).toEqual({ shortest_edge: 800, longest_edge: 1333 });
    });

    it('says when the model\'s processor does not resize by the shorter side', async () => {
      await expect(load({ size: { height: 224, width: 224 } }, { image_size: 480 }))
        .rejects.toThrow('image_size is not supported for object-detection');
      await expect(load(undefined, { image_size: 480 })).rejects.toThrow('image_size is not supported');
    });
  });

  it('retries a task on WASM when its WebGPU run raises, once, and reports it', async () => {
    vi.resetModules();  // the failure count lives in the module: start from zero, so the fresh copy is the mocked one
    await import('./index.js');
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    const wasm = vi.fn(async () => ['bonjour']);
    pipeline.mockReset();
    pipeline.mockResolvedValueOnce(vi.fn()).mockResolvedValueOnce(wasm);
    const runtime = new globalThis.lmLite.BrowserRuntime({ task: 'translation', task_model: 'org/t', backend: 'webgpu' });
    await runtime.init();
    runtime.taskPipeline = vi.fn(async () => { throw new Error('Failed to create a WebGPU compute pipeline'); });

    expect(await runtime.runTask('hello', '{}')).toBe('bonjour');
    expect(pipeline).toHaveBeenLastCalledWith('translation', 'org/t', expect.objectContaining({ device: 'wasm' }));
    expect(runtime.backend).toBe('wasm');
    expect(runtime.fallbackReason).toContain('WebGPU compute pipeline');

    pipeline.mockReset();  // a failure that is not WebGPU's is not retried
    runtime.backend = 'webgpu';
    runtime.taskPipeline = vi.fn(async () => { throw new Error('a bad input'); });
    await expect(runtime.runTask('hello', '{}')).rejects.toThrow('translation failed: a bad input');
    expect(pipeline).not.toHaveBeenCalled();
  });

  it.each([
    ['an empty list', []],
    ['empty text', { text: '  ' }],
    ['a translation with no text', [{ translation_text: '' }]],
  ])('retries a task on WASM when its WebGPU run returns %s, and returns what WASM gives', async (_, empty) => {
    vi.resetModules();
    await import('./index.js');
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockReset();
    pipeline.mockResolvedValueOnce(vi.fn()).mockResolvedValueOnce(vi.fn(async () => empty));  // WASM is empty too
    const runtime = new globalThis.lmLite.BrowserRuntime({ task: 'translation', task_model: 'org/t', backend: 'webgpu' });
    await runtime.init();
    runtime.taskPipeline = vi.fn(async () => empty);

    expect(await runtime._callTask('hello')).toBe(empty);
    expect(pipeline).toHaveBeenLastCalledWith('translation', 'org/t', expect.objectContaining({ device: 'wasm' }));
    expect(runtime.backend).toBe('wasm');
    expect(runtime.fallbackReason).toBe('WebGPU returned an empty result');
  });

  describe('generation on WebGPU', () => {
    const start = async (config = {}) => {
      vi.resetModules();
      await import('./index.js');
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockReset();
      const wasm = vi.fn(async () => [{ generated_text: 'world' }]);
      pipeline.mockResolvedValueOnce(Object.assign(vi.fn(), { model: {} })).mockResolvedValueOnce(Object.assign(wasm, { model: {} }));
      const runtime = new globalThis.lmLite.BrowserRuntime({ generator_model: 'org/g', backend: 'webgpu', ...config });
      await runtime.init();
      return { pipeline, runtime };
    };

    it.each([
      ['raises a WebGPU error', async () => { throw new Error('Failed to create a WebGPU compute pipeline'); }, 'compute pipeline'],
      ['returns empty text', async () => [{ generated_text: ' ' }], 'empty result'],
    ])('retries generate() on WASM when the run %s', async (_, run, reason) => {
      const { pipeline, runtime } = await start();
      runtime.generator = vi.fn(run);

      expect(await runtime.generate('hello')).toBe('world');
      expect(pipeline).toHaveBeenLastCalledWith('text-generation', 'org/g', expect.objectContaining({ device: 'wasm' }));
      expect(runtime.backend).toBe('wasm');
      expect(runtime.fallbackReason).toContain(reason);
    });

    it('does not retry a streamed run, with backend_fallback false, or a failure that is not WebGPU\'s', async () => {
      const { pipeline, runtime } = await start();
      runtime.generator = vi.fn(async () => { throw new Error('Failed to create a WebGPU compute pipeline'); });
      await expect(runtime.generate('hello', false, { streamer: {} })).rejects.toThrow('compute pipeline');
      runtime.generator = vi.fn(async () => { throw new Error('a bad input'); });
      await expect(runtime.generate('hello')).rejects.toThrow('a bad input');
      expect(pipeline).toHaveBeenCalledTimes(1);  // the init() load only

      const off = (await start({ backend_fallback: false })).runtime;
      off.generator = vi.fn(async () => { throw new Error('Failed to create a WebGPU compute pipeline'); });
      await expect(off.generate('hello')).rejects.toThrow('compute pipeline');
      expect(off.backend).toBe('webgpu');
    });
  });

  describe('embedding and classification on WebGPU', () => {
    const start = async (config) => {
      vi.resetModules();
      await import('./index.js');
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockReset();
      pipeline.mockResolvedValueOnce(vi.fn()).mockResolvedValueOnce(vi.fn());
      const runtime = new globalThis.lmLite.BrowserRuntime({ backend_fallback: true, ...config });
      await runtime.init();
      return { pipeline, runtime };
    };
    const broken = async () => { throw new Error('Failed to create a WebGPU compute pipeline'); };

    it.each([
      ['raises a WebGPU error', broken, 'compute pipeline'],
      ['returns nothing', async () => ({ data: [] }), 'empty embedding'],
    ])('retries embed() on WASM when the run %s', async (_, run, reason) => {
      const { pipeline, runtime } = await start({ embedding_model: 'org/e', embedding_backend: 'webgpu' });
      runtime.embedder = vi.fn(run);
      pipeline.mockReset();
      pipeline.mockResolvedValue(vi.fn(async () => ({ data: [1, 2] })));

      expect(await runtime.embed('hi')).toEqual([1, 2]);
      expect(pipeline).toHaveBeenCalledWith('feature-extraction', 'org/e', expect.objectContaining({ device: 'wasm' }));
      expect(runtime.embeddingBackend).toBe('wasm');
      expect(runtime.fallbackReason).toContain(reason);
    });

    it.each([
      ['raises a WebGPU error', broken, 'compute pipeline'],
      ['returns an empty list', async () => [], 'empty result'],
    ])('retries classify() on WASM when the run %s', async (_, run, reason) => {
      const { pipeline, runtime } = await start({ classification_model: 'org/c', backend: 'webgpu' });
      runtime.classifier = vi.fn(run);
      pipeline.mockReset();
      pipeline.mockResolvedValue(vi.fn(async () => [{ label: 'POS', score: 1 }]));

      expect(await runtime.classify('hi')).toEqual([{ label: 'POS', score: 1 }]);
      expect(pipeline).toHaveBeenCalledWith('text-classification', 'org/c', expect.objectContaining({ device: 'wasm' }));
      expect(runtime.backend).toBe('wasm');
      expect(runtime.fallbackReason).toContain(reason);
    });

    it('does not retry on wasm, with backend_fallback false, or a failure that is not WebGPU\'s', async () => {
      const { runtime } = await start({ classification_model: 'org/c', backend: 'webgpu', backend_fallback: false });
      runtime.classifier = vi.fn(broken);
      await expect(runtime.classify('hi')).rejects.toThrow('compute pipeline');
      const gpu = (await start({ embedding_model: 'org/e', embedding_backend: 'webgpu' })).runtime;
      gpu.embedder = vi.fn(async () => { throw new Error('a bad input'); });
      await expect(gpu.embed('hi')).rejects.toThrow('a bad input');
      const wasm = (await start({ embedding_model: 'org/e', embedding_backend: 'wasm' })).runtime;
      wasm.embedder = vi.fn(async () => ({ data: [] }));
      expect(await wasm.embed('hi')).toEqual([]);
    });
  });

  it('rebuilds an image of another copy of Transformers.js before the retry runs it', async () => {
    vi.resetModules();
    await import('./index.js');
    const { pipeline, RawImage } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    const wasm = vi.fn(async () => [{ label: 'cat' }]);
    pipeline.mockReset();
    pipeline.mockResolvedValueOnce(vi.fn()).mockResolvedValueOnce(wasm);
    const runtime = new globalThis.lmLite.BrowserRuntime({ task: 'object-detection', task_model: 'org/d', backend: 'webgpu' });
    await runtime.init();
    runtime.taskPipeline = vi.fn(async () => { throw new Error('Failed to create a WebGPU compute pipeline'); });
    const old = { data: new Uint8ClampedArray(3), width: 1, height: 1, channels: 3 };  // from the copy before the failure

    await runtime._callTask([old, 'label'], { threshold: 0.05 });

    const [inputs, options] = wasm.mock.calls[0];
    expect(inputs[0]).toBeInstanceOf(RawImage);
    expect(inputs[0]).toMatchObject({ width: 1, height: 1, channels: 3 });
    expect([inputs[1], options]).toEqual(['label', { threshold: 0.05 }]);  // nothing else is touched
  });

  it('does not retry a result that has content, or with backend_fallback false', async () => {
    vi.resetModules();
    await import('./index.js');
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockReset();
    pipeline.mockResolvedValue(vi.fn());
    const Runtime = globalThis.lmLite.BrowserRuntime;
    const full = new Runtime({ task: 'translation', task_model: 'org/t', backend: 'webgpu' });
    await full.init();
    full.taskPipeline = vi.fn(async () => [{ translation_text: 'bonjour' }]);
    await full._callTask('hello');
    const off = new Runtime({ task: 'translation', task_model: 'org/t', backend: 'webgpu', backend_fallback: false });
    await off.init();
    off.taskPipeline = vi.fn(async () => []);
    expect(await off._callTask('hello')).toEqual([]);
    expect(pipeline).toHaveBeenCalledTimes(2);  // the two init() loads only
  });

  it('does not try a larger dtype after an out-of-memory error', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockReset();
    pipeline.mockRejectedValue(new Error("Can't create a session. ERROR_CODE: 6, ERROR_MESSAGE: std::bad_alloc"));

    await expect(new BrowserRuntime({ task: 'translation', task_model: 'org/t' }).init()).rejects.toThrow('std::bad_alloc');

    expect(pipeline).toHaveBeenCalledTimes(1);  // q8 only: int8 and fp32 are larger
    expect(pipeline.mock.calls[0][2].dtype).toBe('q8');
  });

  it('still tries the next dtype when one is not available', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockReset();
    pipeline.mockRejectedValueOnce(new Error('Could not locate file: model_quantized.onnx')).mockResolvedValue(vi.fn());

    await new BrowserRuntime({ task: 'translation', task_model: 'org/t' }).init();

    expect(pipeline.mock.calls.map((call) => call[2].dtype)).toEqual(['q8', 'int8']);
  });

  describe('in a browser that refuses a shared WebAssembly memory above 1 GB', () => {
    const PACKING_OFF = { extra: { session: { disable_prepacking: '1' } } };
    // The heap check of lmlite.js is made once per module: start each test from a new one.
    const load = async (refuse) => {
      vi.stubGlobal('WebAssembly', Object.create(WebAssembly, {
        Memory: { value: function (descriptor) { if (refuse && descriptor.maximum > 16384) throw new RangeError('Out of memory'); } },
      }));
      vi.resetModules();
      await import('./index.js');
      return globalThis.lmLite;
    };

    it('loads pipelines and the embedder without weight packing', async () => {
      const { BrowserRuntime: Runtime } = await load(true);
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockReset();
      pipeline.mockResolvedValue(vi.fn());

      await new Runtime({ task: 'translation', task_model: 'org/t' }).init();
      await new Runtime({ embedding_model: 'org/e' }).init();

      expect(pipeline.mock.calls.map((call) => call[2].session_options)).toEqual([PACKING_OFF, PACKING_OFF]);
    });

    it('leaves packing on when the browser accepts a 2 GB memory', async () => {
      const { BrowserRuntime: Runtime } = await load(false);
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockReset();
      pipeline.mockResolvedValue(vi.fn());

      await new Runtime({ task: 'translation', task_model: 'org/t' }).init();

      expect(pipeline.mock.calls[0][2]).not.toHaveProperty('session_options');
    });

    it('creates a bare ONNX session without weight packing too', async () => {
      const { loadOnnxModel: loadModel } = await load(true);
      const ort = await import('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs');
      ort.InferenceSession.create.mockClear();

      await loadModel(new Uint8Array([1, 2, 3]), 'wasm');

      expect(ort.InferenceSession.create.mock.calls.at(-1)[1]).toMatchObject(PACKING_OFF);
    });
  });
});
