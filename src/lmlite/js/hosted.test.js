import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import './index.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

vi.mock('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs', async () => (await import('./test-support.js')).ortMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const { BrowserRuntime, createRuntime, loadModelToCache, getHostedModelBase } = globalThis.lmLite;

describe('Hosted model discovery', () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    ['https://example.test/demo/extensions/kernel/worker.js', 'https://example.test/demo/files/models/'],
    ['https://example.test/demo/pyodide/extensions/kernel/worker.js', 'https://example.test/demo/pyodide/files/models/'],
    ['https://example.test/demo/lab/index.html', 'https://example.test/demo/files/models/'],
  ])('finds the models directory from %s', async (location, expected) => {
    vi.stubGlobal('location', new URL(location));
    const fetch = vi.fn(async () => new Response(JSON.stringify({ models: ['Xenova/gpt2'] })));
    vi.stubGlobal('fetch', fetch);

    expect(await getHostedModelBase('gpt2')).toBe(expected);
    expect(String(fetch.mock.calls[0][0])).toBe(`${expected}manifest.json`);
  });

  it('supports an explicit base URL without a discoverable worker URL', async () => {
    vi.stubGlobal('location', new URL('blob:https://example.test/worker'));
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ models: ['Xenova/gpt2'] }))));

    expect(await getHostedModelBase('gpt2@main', 'https://example.test/models')).toBe('https://example.test/models/');
  });

  it('does not map an explicit Hub revision to an unversioned hosted tree', async () => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    expect(await getHostedModelBase('gpt2@v1', 'https://example.test/models/')).toBeNull();
    expect(fetch).not.toHaveBeenCalled();
  });

  it('falls back when the auto-discovered manifest does not exist', async () => {
    vi.stubGlobal('location', new URL('https://example.test/lab/index.html'));
    vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status: 404 })));
    expect(await getHostedModelBase('gpt2')).toBeNull();
  });

  it('does not ignore failure at an explicit manifest URL', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status: 404 })));
    await expect(getHostedModelBase('gpt2', 'https://example.test/models/')).rejects.toThrow('manifest request failed');
  });

  describe('when the manifest request does not give a usable answer', () => {
    const listed = () => new Response(JSON.stringify({ models: ['Xenova/gpt2'] }));

    beforeEach(() => {
      vi.useFakeTimers({ toFake: ['setTimeout'] });
      vi.stubGlobal('location', new URL('https://example.test/lab/index.html'));
    });

    afterEach(() => {
      vi.useRealTimers();
      vi.restoreAllMocks();
    });

    // The retries wait between attempts, so run the timers, with the rejection handled as soon as it happens.
    async function settle(promise) {
      const outcome = promise.then((value) => ({ value }), (error) => ({ error }));
      await vi.runAllTimersAsync();
      return await outcome;
    }

    it('tries again after a 5xx and uses the manifest that follows', async () => {
      const fetch = vi.fn()
        .mockResolvedValueOnce(new Response('', { status: 503 }))
        .mockResolvedValueOnce(new Response('', { status: 503 }))
        .mockResolvedValueOnce(listed());
      vi.stubGlobal('fetch', fetch);

      expect((await settle(getHostedModelBase('gpt2'))).value).toBe('https://example.test/files/models/');
      expect(fetch).toHaveBeenCalledTimes(3);
    });

    it.each([
      ['a 503', () => new Response('', { status: 503 })],
      ['a network error', () => Promise.reject(new TypeError('NetworkError when attempting to fetch resource.'))],
    ])('treats %s on the auto-discovered manifest as nothing hosted, with a warning', async (name, answer) => {
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
      const fetch = vi.fn(async () => answer());
      vi.stubGlobal('fetch', fetch);

      expect((await settle(getHostedModelBase('gpt2'))).value).toBeNull();
      expect(fetch).toHaveBeenCalledTimes(3);
      expect(warn.mock.calls[0][0]).toContain('loading from the Hub');
    });

    it('does not retry a 404, the normal answer of a site that hosts no models', async () => {
      const fetch = vi.fn(async () => new Response('', { status: 404 }));
      vi.stubGlobal('fetch', fetch);

      expect((await settle(getHostedModelBase('gpt2'))).value).toBeNull();
      expect(fetch).toHaveBeenCalledTimes(1);
    });

    it('still reports an invalid manifest that did arrive, even when auto-discovered', async () => {
      vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ models: [5] }))));

      expect((await settle(getHostedModelBase('gpt2'))).error.message).toContain('Invalid hosted model manifest');
    });

    it('keeps raising for an explicit manifest URL that stays unavailable, after the same retries', async () => {
      const fetch = vi.fn(async () => new Response('', { status: 503 }));
      vi.stubGlobal('fetch', fetch);

      expect((await settle(getHostedModelBase('gpt2', 'https://example.test/models/'))).error.message).toContain('manifest request failed: 503');
      expect(fetch).toHaveBeenCalledTimes(3);
    });

    it('lets an explicit manifest URL recover from one network error', async () => {
      const fetch = vi.fn()
        .mockRejectedValueOnce(new TypeError('NetworkError'))
        .mockResolvedValueOnce(listed());
      vi.stubGlobal('fetch', fetch);

      expect((await settle(getHostedModelBase('gpt2', 'https://example.test/models/'))).value).toBe('https://example.test/models/');
    });
  });

  it('falls back for models not listed in the manifest', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ models: ['org/other'] }))));
    expect(await getHostedModelBase('gpt2', 'https://example.test/models/')).toBeNull();
  });

  it.each([{}, { models: ['../model'] }, { models: [5] }])('rejects invalid manifests %j', async (manifest) => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify(manifest))));
    await expect(getHostedModelBase('gpt2', 'https://example.test/models/')).rejects.toThrow('Invalid hosted model manifest');
  });
});

describe('Helper functions', () => {
  it('should be exposed globally', () => {
    expect(typeof globalThis.lmLite.loadModelToCache).toBe('function');
    expect(globalThis.loadModelToCache).toBeUndefined();  // only the lmLite namespace is global
    expect(globalThis.createRuntime).toBeUndefined();
  });

  it('should create BrowserRuntime instances', () => {
    const llm = createRuntime({ generator_model: 'gpt2' });

    expect(llm).toBeInstanceOf(BrowserRuntime);
    expect(llm.generatorModel).toBe('gpt2');
  });
});

describe('Hosted model export', () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    'https://example.test/demo/models/Xenova/gpt2/onnx/model.onnx',
    'https://huggingface.co/Xenova/gpt2/resolve/main/onnx/model.onnx',
  ])('preserves nested asset paths for %s', async (url) => {
    const cache = { match: vi.fn(async () => new Response(new Uint8Array([1, 2, 3]))) };
    vi.stubGlobal('caches', { open: vi.fn(async () => cache) });
    const llm = new BrowserRuntime({});

    const result = await llm._exportViaPython('Xenova/gpt2', 'transformers-cache', [{ url }]);

    expect(result.files[0].filename).toBe('onnx/model.onnx');
    expect(result.files[0].data).toEqual(new Uint8Array([1, 2, 3]));
  });
});
