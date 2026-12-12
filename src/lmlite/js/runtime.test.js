import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import './index.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

vi.mock('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs', async () => (await import('./test-support.js')).ortMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const { BrowserRuntime, createRuntime } = globalThis.lmLite;

describe('the names before the runtime was renamed', () => {
  it('still point at the runtime', () => {
    expect(globalThis.lmLite.createLLM).toBe(globalThis.lmLite.createRuntime);
    expect(globalThis.lmLite.BrowserLLM).toBe(globalThis.lmLite.BrowserRuntime);
  });
});

describe('BrowserRuntime Constructor', () => {
  it('should initialize with minimal config', () => {
    const config = { generator_model: 'gpt2' };
    const llm = new BrowserRuntime(config);

    expect(llm.generatorModel).toBe('gpt2');
    expect(llm.embedding.model).toBeUndefined();
    expect(llm.backend).toBe('wasm');
  });

  it('should set classification_model when provided', () => {
    const config = {
      classification_model: 'distilbert-base-uncased-finetuned-sst-2-english'
    };
    const llm = new BrowserRuntime(config);

    expect(llm.classification.model).toBe('distilbert-base-uncased-finetuned-sst-2-english');
    expect(llm.generatorModel).toBeUndefined();
  });

  it('should normalize backend to lowercase', () => {
    const config = { backend: 'WEBGPU', generator_model: 'gpt2' };
    const llm = new BrowserRuntime(config);

    expect(llm.backend).toBe('webgpu');
  });

  it('should set default values for generation parameters', () => {
    const config = { generator_model: 'gpt2' };
    const llm = new BrowserRuntime(config);

    expect(llm.max_new_tokens).toBe(50);
    expect(llm.temperature).toBe(0.7);
    expect(llm.top_k).toBe(50);
    expect(llm.do_sample).toBe(true);
  });

  it('should store explicit dtype options', () => {
    const config = {
      generator_model: 'gpt2',
      dtype: 'fp32',
      dtype_fallbacks: ['fp32', 'int8'],
    };
    const llm = new BrowserRuntime(config);

    expect(llm.dtype).toBe('fp32');
    expect(llm.dtypeFallbacks).toEqual(['fp32', 'int8']);
  });

  it('should allow overriding default parameters', () => {
    const config = {
      generator_model: 'gpt2',
      max_new_tokens: 100,
      temperature: 0.5,
      top_k: 30
    };
    const llm = new BrowserRuntime(config);

    expect(llm.max_new_tokens).toBe(100);
    expect(llm.temperature).toBe(0.5);
    expect(llm.top_k).toBe(30);
  });
});

describe('BrowserRuntime dtype handling', () => {
  it('should honor explicit dtype override', async () => {
    const llm = new BrowserRuntime({ generator_model: 'gpt2', dtype: 'fp32' });
    const pipelineFn = vi.fn(async () => 'pipeline');

    await llm._loadPipelineWithDtypeFallback(
      pipelineFn,
      'text-generation',
      'Xenova/gpt2',
      { device: 'wasm' },
      ['q8', 'int8', 'fp32']
    );

    expect(pipelineFn).toHaveBeenCalledTimes(1);
    expect(pipelineFn).toHaveBeenCalledWith(
      'text-generation',
      'Xenova/gpt2',
      { device: 'wasm', dtype: 'fp32' }
    );
  });

  it('should use configured dtype fallback order', async () => {
    const llm = new BrowserRuntime({
      generator_model: 'gpt2',
      dtype_fallbacks: ['int8', 'fp32'],
    });
    const pipelineFn = vi
      .fn()
      .mockRejectedValueOnce(new Error("Can't create a session. ERROR_CODE: 1"))
      .mockResolvedValueOnce('pipeline');

    await llm._loadPipelineWithDtypeFallback(
      pipelineFn,
      'text-generation',
      'Xenova/gpt2',
      { device: 'wasm' },
      ['q8', 'fp16']
    );

    expect(pipelineFn).toHaveBeenNthCalledWith(
      1,
      'text-generation',
      'Xenova/gpt2',
      { device: 'wasm', dtype: 'int8' }
    );
    expect(pipelineFn).toHaveBeenNthCalledWith(
      2,
      'text-generation',
      'Xenova/gpt2',
      { device: 'wasm', dtype: 'fp32' }
    );
  });
});

describe('BrowserRuntime initialization progress', () => {
  it('uses individual hosted files for selected models and preserves remote fallback for others', async () => {
    const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockImplementation(async (_task, _model, options) => {
      options.progress_callback({ status: 'progress', file: 'model.onnx', loaded: 1, total: 2 });
      return vi.fn(async () => []);
    });
    const llm = new BrowserRuntime({
      generator_model: 'gpt2',
      embedding_model: 'org/embedding',
      hosted_model_base: 'https://example.test/demo/models/',
      hosted_models: ['Xenova/gpt2'],
      dtype: 'fp32',
    });
    pipeline.mockClear();

    await llm.init(vi.fn());

    expect(env.allowLocalModels).toBe(true);
    expect(env.localModelPath).toBe('https://example.test/demo/models/');
    expect(pipeline).toHaveBeenNthCalledWith(1, 'text-generation', 'Xenova/gpt2',
      expect.objectContaining({ local_files_only: true, dtype: 'fp32' }));
    expect(pipeline.mock.calls[1][2].local_files_only).toBeUndefined();

    await new BrowserRuntime({}).init();
    expect(env.allowLocalModels).toBe(false);
  });

  it('serves Hub requests for hosted models from the hosted files', async () => {
    const { pipeline, env } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockImplementation(async () => vi.fn(async () => []));
    const original = vi.fn(async () => new Response('{}'));
    env.fetch = original;
    await new BrowserRuntime({
      generator_model: 'gpt2',
      hosted_model_base: 'https://example.test/demo/models/',
      hosted_models: ['Xenova/gpt2'],
    }).init();

    await env.fetch('https://huggingface.co/Xenova/gpt2/resolve/main/tokenizer_config.json', { method: 'GET' });
    await env.fetch('https://huggingface.co/org/other/resolve/main/tokenizer_config.json');

    expect(original.mock.calls).toEqual([
      ['https://example.test/demo/models/Xenova/gpt2/tokenizer_config.json', { method: 'GET' }],
      ['https://huggingface.co/org/other/resolve/main/tokenizer_config.json', undefined],
    ]);
  });

  it('forwards download progress and warm-up status to the notebook callback', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    const generator = vi.fn(async () => []);
    pipeline.mockImplementation(async (_task, _model, options) => {
      options.progress_callback({
        status: 'progress', file: 'onnx/model.onnx', loaded: 25, total: 100,
      });
      options.progress_callback({ status: 'ready' });
      return generator;
    });
    const callback = vi.fn();
    const llm = new BrowserRuntime({ generator_model: 'gpt2' });

    await llm.init(callback);

    expect(callback).toHaveBeenCalledWith(
      'Xenova/gpt2', 'progress', 'onnx/model.onnx', 25, 100
    );
    expect(callback).toHaveBeenCalledWith('Xenova/gpt2', 'initializing', '', 0, 0);
    expect(callback).toHaveBeenCalledWith('Xenova/gpt2', 'warming up', '', 0, 0);
    expect(generator).toHaveBeenCalledWith('test', { max_new_tokens: 1 });
    expect(callback).toHaveBeenLastCalledWith('', 'ready', '', 0, 0);
  });

  it('yields a macrotask before each generation step so kernels can resume between tokens', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    const events = [];
    const forward = vi.fn(async function () { events.push(this === model ? 'forward' : 'unbound'); });
    const model = { forward };
    const generator = Object.assign(vi.fn(async () => []), { model });
    pipeline.mockImplementation(async () => generator);
    const llm = new BrowserRuntime({ generator_model: 'gpt2' });
    await llm.init();

    setTimeout(() => events.push('macrotask'), 0);
    await llm.generator.model.forward('inputs');
    expect(events).toEqual(['macrotask', 'forward']);
    expect(forward).toHaveBeenCalledWith('inputs');
  });

  it.each(['embedding_model', 'classification_model'])(
    'forwards progress for %s',
    async (modelKey) => {
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockImplementation(async (_task, _model, options) => {
        options.progress_callback({
          status: 'progress', file: 'model.onnx', loaded: 5, total: 10,
        });
        return vi.fn();
      });
      const callback = vi.fn();

      await new BrowserRuntime({ [modelKey]: 'test-model' }).init(callback);

      expect(callback).toHaveBeenCalledWith('Xenova/test-model', 'progress', 'model.onnx', 5, 10);
    }
  );

  it('still initializes without a progress callback', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockImplementation(async (_task, _model, options) => {
      options.progress_callback({ status: 'downloading', file: 'model.onnx' });
      return vi.fn(async () => []);
    });

    await expect(new BrowserRuntime({ generator_model: 'gpt2' }).init()).resolves.toBeUndefined();
  });
});

describe('BrowserRuntime.dispose()', () => {
  it('releases all loaded pipelines and is safe to repeat', async () => {
    const llm = new BrowserRuntime({});
    const pipelines = ['generator', 'embedder', 'classifier'].map(name => {
      const pipeline = { dispose: vi.fn(async () => {}) };
      llm[name] = pipeline;
      return pipeline;
    });
    await llm.dispose();
    await llm.dispose();
    for (const pipeline of pipelines) {
      expect(pipeline.dispose).toHaveBeenCalledTimes(1);
    }
    expect(llm.generator).toBeNull();
    expect(llm.embedder).toBeNull();
    expect(llm.classifier).toBeNull();
    await expect(llm.generate('hello')).rejects.toThrow('Generator model not initialized');
    await expect(llm.embed('hello')).rejects.toThrow('No embedding model configured');
    await expect(llm.classify('hello')).rejects.toThrow('No classification model configured');
  });

  it('attempts every cleanup and retains failed pipelines for retry', async () => {
    const llm = new BrowserRuntime({});
    const generator = { dispose: vi.fn().mockRejectedValueOnce(new Error('session release failed'))
      .mockResolvedValueOnce(undefined) };
    const embedder = { dispose: vi.fn(async () => {}) };
    const classifier = { dispose: vi.fn().mockRejectedValueOnce(new Error('GPU release failed'))
      .mockResolvedValueOnce(undefined) };
    Object.assign(llm, { generator, embedder, classifier });

    await expect(llm.dispose()).rejects.toThrow(
      'Failed to dispose generator: session release failed; Failed to dispose classifier: GPU release failed'
    );
    expect(llm.generator).toBe(generator);
    expect(llm.classifier).toBe(classifier);
    expect(llm.embedder).toBeNull();
    expect(embedder.dispose).toHaveBeenCalledTimes(1);
    await llm.dispose();
    expect(llm.generator).toBeNull();
    expect(llm.classifier).toBeNull();
    expect(embedder.dispose).toHaveBeenCalledTimes(1);
  });

  it('does not clear cached downloads', async () => {
    const deleteCache = vi.fn();
    vi.stubGlobal('caches', { delete: deleteCache });
    try {
      await new BrowserRuntime({}).dispose();
      expect(deleteCache).not.toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe('BrowserRuntime.classify()', () => {
  let llm;

  beforeEach(() => {
    const config = { classification_model: 'distilbert' };
    llm = new BrowserRuntime(config);
  });

  it('should throw error if classifier not initialized', async () => {
    await expect(llm.classify('test')).rejects.toThrow('No classification model configured');
  });

  it('should call classifier with correct parameters', async () => {
    const mockResult = [{ label: 'POSITIVE', score: 0.99 }];
    llm.classifier = vi.fn(async () => mockResult);

    const result = await llm.classify('I love this!');

    expect(llm.classifier).toHaveBeenCalledWith('I love this!');
    expect(result).toEqual(mockResult);
  });

  it('should pass top_k parameter to classifier', async () => {
    const mockResult = [
      { label: 'POSITIVE', score: 0.99 },
      { label: 'NEGATIVE', score: 0.01 }
    ];
    llm.classifier = vi.fn(async () => mockResult);

    const result = await llm.classify('mixed sentiment', 2);

    expect(llm.classifier).toHaveBeenCalledWith('mixed sentiment', { top_k: 2 });
    expect(result).toHaveLength(2);
  });
});

describe('BrowserRuntime.generate()', () => {
  let llm;

  beforeEach(() => {
    const config = { generator_model: 'gpt2', max_new_tokens: 100 };
    llm = new BrowserRuntime(config);
  });

  it('should throw error if generator not initialized', async () => {
    await expect(llm.generate('test')).rejects.toThrow('Generator model not initialized. Call init() first.');
  });

  it('should call generator with prompt and max_new_tokens', async () => {
    const mockResult = [{ generated_text: 'Hello world' }];
    llm.generator = vi.fn(async () => mockResult);

    const result = await llm.generate('Hello');

    expect(llm.generator).toHaveBeenCalledWith('Hello', { max_new_tokens: 100, return_full_text: true, temperature: 0.7, top_k: 50, do_sample: true, stopping_criteria: expect.anything() });
    expect(result).toBe('Hello world');
  });

  it('should request only newly generated text when return_full_text is false', async () => {
    llm = new BrowserRuntime({ generator_model: 'gpt2', return_full_text: false });
    llm.generator = vi.fn(async () => [{ generated_text: 'world' }]);

    expect(await llm.generate('Hello')).toBe('world');
    expect(llm.generator).toHaveBeenCalledWith('Hello', {
      max_new_tokens: 50, return_full_text: false, temperature: 0.7, top_k: 50, do_sample: true, stopping_criteria: expect.anything()
    });
  });
});
