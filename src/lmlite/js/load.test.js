import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import './index.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

vi.mock('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs', async () => (await import('./test-support.js')).ortMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const { BrowserRuntime } = globalThis.lmLite;

describe('BrowserRuntime embedding dtype pinning', () => {
  it.each([
    ['wasm', 'webgpu', null],
    ['WEBGPU', 'wasm', 'q8'],
  ])('loads embeddings on %s independently of backend=%s', async (embedding_backend, backend, embedding_dtype) => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockImplementation(async () => vi.fn(async () => []));
    pipeline.mockClear();
    const llm = new BrowserRuntime({
      generator_model: 'gpt2',
      embedding_model: 'org/embedding',
      classification_model: 'org/classifier',
      backend,
      embedding_backend,
      embedding_dtype,
      dtype: 'fp32',
      hosted_model_base: 'https://example.test/models/',
      hosted_models: ['org/embedding'],
    });

    await llm.init();

    const embeddingCall = pipeline.mock.calls.find(c => c[0] === 'feature-extraction');
    expect(embeddingCall[2]).toEqual(expect.objectContaining({
      device: embedding_backend.toLowerCase(),
      local_files_only: true,
      progress_callback: expect.any(Function),
    }));
    expect(embeddingCall[2].dtype).toBe(embedding_dtype ?? undefined);
    for (const call of pipeline.mock.calls.filter(c => c[0] !== 'feature-extraction')) {
      expect(call[2]).toEqual(expect.objectContaining({ device: backend, dtype: 'fp32' }));
    }
  });

  it.each(['cpu', ''])('rejects invalid embedding backend %j before loading models', async (embedding_backend) => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockClear();

    await expect(new BrowserRuntime({ embedding_model: 'org/embedding', embedding_backend }).init())
      .rejects.toThrow('Invalid embedding_backend');
    expect(pipeline).not.toHaveBeenCalled();
  });

  it('does not fall back to WASM when WebGPU embedding loading fails with backend_fallback false', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockRejectedValue(new Error('WebGPU unavailable'));
    pipeline.mockClear();

    await expect(new BrowserRuntime({
      embedding_model: 'org/embedding', embedding_backend: 'webgpu', backend_fallback: false,
    }).init()).rejects.toThrow("Failed to load embedding model 'org/embedding': WebGPU unavailable");
    expect(pipeline).toHaveBeenCalledTimes(1);
    expect(pipeline.mock.calls[0][2].device).toBe('webgpu');
  });

  describe('backend fallback without WebGPU', () => {
    const noGpu = () => vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => null } });
    const load = async (config) => {
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockReset();
      pipeline.mockResolvedValue(vi.fn());
      const runtime = new BrowserRuntime(config);
      await runtime.init();
      return { pipeline, runtime };
    };

    it('uses wasm for every model when there is no adapter', async () => {
      noGpu();
      const { pipeline, runtime } = await load({
        classification_model: 'org/cls', embedding_model: 'org/emb', embedding_backend: 'webgpu', backend: 'webgpu',
      });
      expect(runtime.backend).toBe('wasm');
      expect(pipeline.mock.calls.map(c => c[2].device)).toEqual(['wasm', 'wasm']);
    });

    it('uses wasm when navigator.gpu is missing', async () => {
      vi.stubGlobal('navigator', {});
      expect((await load({ classification_model: 'org/cls', backend: 'webgpu' })).runtime.backend).toBe('wasm');
    });

    it('uses wasm when asking the browser for an adapter throws', async () => {
      vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => { throw new Error('blocked'); } } });
      expect((await load({ classification_model: 'org/cls', backend: 'webgpu' })).runtime.backend).toBe('wasm');
    });

    it('keeps webgpu with backend_fallback false, and the load fails as before', async () => {
      noGpu();
      const { pipeline, runtime } = await load({ classification_model: 'org/cls', backend: 'webgpu', backend_fallback: false });
      expect(runtime.backend).toBe('webgpu');
      expect(pipeline.mock.calls[0][2].device).toBe('webgpu');
    });

    it('keeps webgpu when there is an adapter', async () => {
      expect((await load({ classification_model: 'org/cls', backend: 'webgpu' })).runtime.backend).toBe('webgpu');
    });

    describe('after a WebGPU load failure', () => {
      const tooManyBuffers = 'no available backend found. ERR: [webgpu] Error: Too many storage buffers in shader. Current: 10, Max is 9';
      const failOnWebgpu = async (message) => {
        const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
        pipeline.mockReset();
        pipeline.mockImplementation(async (task, model, options) => {
          if (options.device === 'webgpu') throw new Error(message);
          return vi.fn(async () => []);
        });
        return pipeline;
      };

      it('retries a classifier once on wasm, keeps the dtype order, and reports why', async () => {
        const pipeline = await failOnWebgpu(tooManyBuffers);
        const runtime = new BrowserRuntime({ classification_model: 'org/cls', backend: 'webgpu', dtype: 'q4' });
        await runtime.init();

        expect(pipeline.mock.calls.map(c => [c[2].device, c[2].dtype])).toEqual([['webgpu', 'q4'], ['wasm', 'q4']]);
        expect(runtime.backend).toBe('wasm');
        expect(runtime.fallbackReason).toContain('Too many storage buffers');
      });

      it('loads a task fp32 first on webgpu and q8 first on wasm', async () => {
        const pipeline = await failOnWebgpu(tooManyBuffers);
        await new BrowserRuntime({ task: 'translation', task_model: 'org/t', backend: 'webgpu' }).init();

        expect(pipeline.mock.calls.map(c => [c[2].device, c[2].dtype])).toEqual([['webgpu', 'fp32'], ['wasm', 'q8']]);
      });

      it('frees a generator that loaded but failed to warm up before the retry', async () => {
        const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
        const dispose = vi.fn(async () => {});
        const order = [];
        pipeline.mockReset();
        pipeline.mockImplementation(async (task, model, options) => {
          order.push(`load ${options.device}`);
          const generator = vi.fn(async () => {
            if (options.device === 'webgpu') throw new Error('Device lost');
          });
          generator.model = {};
          generator.dispose = async () => { order.push('dispose'); await dispose(); };
          return generator;
        });
        const runtime = new BrowserRuntime({ generator_model: 'org/gen', backend: 'webgpu', dtype: 'q4' });
        await runtime.init();

        expect(order).toEqual(['load webgpu', 'dispose', 'load wasm']);
        expect(runtime.backend).toBe('wasm');
      });

      it('still retries on wasm when freeing the failed generator throws', async () => {
        const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
        pipeline.mockReset();
        pipeline.mockImplementation(async (task, model, options) => {
          const generator = vi.fn(async () => {
            if (options.device === 'webgpu') throw new Error('Device lost');
          });
          generator.model = {};
          generator.dispose = async () => { throw new Error('release failed'); };
          return generator;
        });
        const runtime = new BrowserRuntime({ generator_model: 'org/gen', backend: 'webgpu', dtype: 'q4' });
        await runtime.init();

        expect(pipeline.mock.calls.map(c => c[2].device)).toEqual(['webgpu', 'wasm']);
        expect(runtime.backend).toBe('wasm');
      });

      it('retries an embedder on wasm with its pinned dtype', async () => {
        const pipeline = await failOnWebgpu(tooManyBuffers);
        const runtime = new BrowserRuntime({
          embedding_model: 'org/emb', embedding_backend: 'webgpu', embedding_dtype: 'q8',
        });
        await runtime.init();

        expect(pipeline.mock.calls.map(c => [c[2].device, c[2].dtype])).toEqual([['webgpu', 'q8'], ['wasm', 'q8']]);
        expect(runtime.embeddingBackend).toBe('wasm');
      });

      it('loads the next model on the backend the first one ended up on', async () => {
        const pipeline = await failOnWebgpu(tooManyBuffers);
        await new BrowserRuntime({ classification_model: 'org/cls', task: 'translation', task_model: 'org/t', backend: 'webgpu' }).init();

        expect(pipeline.mock.calls.map(c => c[2].device)).toEqual(['webgpu', 'wasm', 'wasm']);
      });

      it.each([
        ['out of memory', 'no available backend found. ERR: [webgpu] RangeError: Out of memory'],
        ['a dropped download', 'no available backend found. ERR: [webgpu] TypeError: Failed to fetch'],
        ['a missing file', 'Could not locate file: model.onnx'],
      ])('does not retry %s', async (name, message) => {
        const pipeline = await failOnWebgpu(message);
        await expect(new BrowserRuntime({ classification_model: 'org/cls', backend: 'webgpu', dtype: 'q4' }).init())
          .rejects.toThrow(message);
        expect(pipeline.mock.calls.map(c => c[2].device)).toEqual(['webgpu']);
      });

      it('does not retry with backend_fallback false', async () => {
        const pipeline = await failOnWebgpu(tooManyBuffers);
        await expect(new BrowserRuntime({
          classification_model: 'org/cls', backend: 'webgpu', dtype: 'q4', backend_fallback: false,
        }).init()).rejects.toThrow('Too many storage buffers');
        expect(pipeline).toHaveBeenCalledTimes(1);
      });

      it('names both failures when the retry fails too', async () => {
        const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
        pipeline.mockReset();
        pipeline.mockImplementation(async (task, model, options) => {
          throw new Error(options.device === 'webgpu' ? tooManyBuffers : 'unsupported operator');
        });
        await expect(new BrowserRuntime({ classification_model: 'org/cls', backend: 'webgpu', dtype: 'q4' }).init())
          .rejects.toThrow(/unsupported operator \(WebGPU had failed first: .*Too many storage buffers/);
      });
    });

    it('leaves wasm and an unset embedding device alone', async () => {
      noGpu();
      const { pipeline } = await load({ embedding_model: 'org/emb', backend: 'wasm' });
      expect(pipeline.mock.calls[0][2].device).toBeUndefined();
    });
  });

  describe('the message when a generator or task model fails', () => {
    const failing = async (options, mock) => {
      const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
      pipeline.mockReset();
      mock(pipeline);
      return new BrowserRuntime(options).init().then(() => null, (error) => error.message);
    };

    it('says a WASM out-of-memory error is memory, and keeps the runtime message', async () => {
      const message = await failing({ generator_model: 'distilgpt2', backend: 'wasm' }, (pipeline) =>
        pipeline.mockRejectedValue(new Error('no available backend found. ERR: [wasm] RangeError: Out of memory')));

      expect(message).toContain("Failed to load text-generation model 'distilgpt2': no available backend found. ERR: [wasm] RangeError: Out of memory");
      expect(message).toContain('ran out of memory');
      expect(message).toContain("backend 'wasm'");
      expect(message).toContain('Transformers.js 4.3.2');
      expect(message).not.toContain('may not be supported');
    });

    it('names the warm-up stage when the model loaded but could not generate', async () => {
      const message = await failing({ generator_model: 'gpt2' }, (pipeline) =>
        pipeline.mockResolvedValue(Object.assign(vi.fn().mockRejectedValue(new Error('session run failed')), { model: {} })));

      expect(message).toContain("Failed to warm up text-generation model 'gpt2': session run failed");
      expect(message).toContain('loaded but could not generate one token');
    });

    it('lists the dtypes tried when none is available, and keeps the compatibility advice', async () => {
      const message = await failing({ generator_model: 'org/model', dtype_fallbacks: ['q4', 'fp32'] }, (pipeline) =>
        pipeline.mockRejectedValue(new Error('Could not locate file model.onnx')));

      expect(message).toContain("Failed to load text-generation model 'org/model': Could not locate file model.onnx");
      expect(message).toMatch(/dtype \w+( then \w+)+/);
      expect(message).toContain('may not be supported');
    });

    it.each([
      ['Safari', 'Load failed'],
      ['Chrome', 'Failed to fetch'],
      ['Firefox', 'NetworkError when attempting to fetch resource.'],
    ])('says a failed fetch in %s is a fetch, not an unsupported model', async (_browser, text) => {
      const message = await failing({ generator_model: 'org/model', backend: 'webgpu' }, (pipeline) =>
        pipeline.mockRejectedValue(new TypeError(text)));

      expect(message).toContain(`Failed to load text-generation model 'org/model': ${text}`);
      expect(message).toContain('A file could not be fetched');
      expect(message).toContain("fails only with backend 'webgpu'");
      expect(message).not.toContain('may not be supported');
      expect(message).toContain("backend 'webgpu'");
    });

    it('suggests the other backend only after a WebGPU failure', async () => {
      const message = await failing({ generator_model: 'org/model', backend: 'wasm' }, (pipeline) =>
        pipeline.mockRejectedValue(new TypeError('Failed to fetch')));

      expect(message).toContain('A file could not be fetched');
      expect(message).not.toContain('fails only with backend');
    });

    it('says a fetch that fails during the warm-up is a fetch too', async () => {
      const message = await failing({ generator_model: 'gpt2', backend: 'webgpu' }, (pipeline) =>
        pipeline.mockResolvedValue(Object.assign(vi.fn().mockRejectedValue(new TypeError('Load failed')), { model: {} })));

      expect(message).toContain("Failed to warm up text-generation model 'gpt2': Load failed");
      expect(message).toContain('A file could not be fetched');
      expect(message).not.toContain('could not generate one token');
    });

    it('treats a message that is both out of memory and a fetch failure as memory', async () => {
      const message = await failing({ generator_model: 'org/model' }, (pipeline) =>
        pipeline.mockRejectedValue(new Error('Failed to fetch: out of memory')));

      expect(message).toContain('ran out of memory');
      expect(message).not.toContain('A file could not be fetched');
    });

    it('gives a task model a fetch failure message too', async () => {
      const message = await failing({ task: 'translation', task_model: 'org/foo', backend: 'webgpu' }, (pipeline) =>
        pipeline.mockRejectedValue(new TypeError('Load failed')));

      expect(message).toContain("Failed to load translation model 'org/foo': Load failed");
      expect(message).toContain('A file could not be fetched');
    });

    it('gives a task model the same message', async () => {
      const message = await failing({ task: 'translation', task_model: 'org/foo' }, (pipeline) =>
        pipeline.mockRejectedValue(new Error('failed to allocate a buffer of size 1733430199')));

      expect(message).toContain("Failed to load translation model 'org/foo': failed to allocate a buffer of size 1733430199");
      expect(message).toContain('ran out of memory');
    });
  });

  it('surfaces a pinned dtype failure without retrying', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockRejectedValue(new Error('Could not locate file model_quantized.onnx'));
    pipeline.mockClear();

    await expect(new BrowserRuntime({
      embedding_model: 'org/embedding',
      embedding_dtype: 'q8',
      dtype_fallbacks: ['fp32'],
    }).init()).rejects.toThrow(
      "Failed to load embedding model 'org/embedding': Could not locate file model_quantized.onnx"
    );

    expect(pipeline).toHaveBeenCalledTimes(1);
    expect(pipeline).toHaveBeenCalledWith(
      'feature-extraction', 'org/embedding', expect.objectContaining({ dtype: 'q8' })
    );
  });

  it('loads feature-extraction with no dtype by default', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockImplementation(async () => vi.fn(async () => ({ data: [0] })));
    pipeline.mockClear();

    await new BrowserRuntime({ embedding_model: 'org/embedding' }).init();

    const call = pipeline.mock.calls.find((c) => c[0] === 'feature-extraction');
    expect(call).toBeDefined();
    expect(call[2].dtype).toBeUndefined();
  });

  it('pins the feature-extraction dtype when embedding_dtype is set', async () => {
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    const embedder = vi.fn(async () => ({ data: [0] }));
    pipeline.mockImplementation(async () => embedder);
    pipeline.mockClear();

    await new BrowserRuntime({ embedding_model: 'org/embedding', embedding_dtype: 'q8' }).init();

    const call = pipeline.mock.calls.find((c) => c[0] === 'feature-extraction');
    expect(call).toBeDefined();
    expect(call[2]).toEqual(expect.objectContaining({ dtype: 'q8' }));
    expect(embedder).not.toHaveBeenCalled();
  });

  it('embedding_dtype is NOT overridden by the generator dtype / dtype_fallbacks', async () => {
    // dtype and dtype_fallbacks target the generator/classifier pipelines. They
    // must never leak into the embedding pin — the embedding dtype must stay q8.
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockImplementation(async () => vi.fn(async () => ({ data: [0] })));
    pipeline.mockClear();

    await new BrowserRuntime({
      embedding_model: 'org/embedding',
      embedding_dtype: 'q8',
      dtype: 'fp32',
      dtype_fallbacks: ['int8', 'fp16'],
    }).init();

    const call = pipeline.mock.calls.find((c) => c[0] === 'feature-extraction');
    expect(call).toBeDefined();
    expect(call[2].dtype).toBe('q8');
  });

  it('does not pass a backend/device to the embedding pipeline (preserves prior behavior)', async () => {
    // The embedding pipeline keeps Transformers.js's default device selection;
    // `backend` applies only to the generator/classifier pipelines.
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockImplementation(async () => vi.fn(async () => ({ data: [0] })));
    pipeline.mockClear();

    await new BrowserRuntime({
      embedding_model: 'org/embedding',
      embedding_dtype: 'q8',
      backend: 'webgpu',
    }).init();

    const call = pipeline.mock.calls.find((c) => c[0] === 'feature-extraction');
    expect(call).toBeDefined();
    expect(call[2].device).toBeUndefined();
  });
});
