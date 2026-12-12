import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { isModelCached, loadModelToCache, getCachedModels, clearModelCache } from './cache.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const HUB = 'https://huggingface.co';

function mockModelCaches(contents) {
  const stores = Object.fromEntries(Object.entries(contents).map(([name, entries]) => {
    const map = new Map(Object.entries(entries));
    return [name, {
      keys: vi.fn(async () => [...map.keys()].map(url => ({ url }))),
      match: vi.fn(async ({ url }) => {
        const [length, body = ''] = [map.get(url)].flat();
        return new Response(body, { headers: length == null ? {} : { 'Content-Length': String(length) } });
      }),
      delete: vi.fn(async ({ url }) => map.delete(url)),
    }];
  }));
  vi.stubGlobal('caches', {
    keys: vi.fn(async () => Object.keys(stores)),
    open: vi.fn(async (name) => stores[name]),
  });
  return stores;
}

describe('isModelCached()', () => {
  it('should return false when no cache exists', async () => {
    globalThis.caches = { keys: vi.fn(async () => []) };

    const result = await isModelCached('gpt2');

    expect(result).toBe(false);
  });

  it('should return false when model is not in cache', async () => {
    const mockCache = { keys: vi.fn(async () => [{ url: 'https://huggingface.co/Xenova/other-model/resolve/main/config.json' }]) };
    globalThis.caches = {
      keys: vi.fn(async () => ['transformers-cache']),
      open: vi.fn(async () => mockCache),
    };

    const result = await isModelCached('gpt2');

    expect(result).toBe(false);
  });

  it('should return true when model files are in cache', async () => {
    const mockCache = { keys: vi.fn(async () => [{ url: 'https://huggingface.co/Xenova/gpt2/resolve/main/config.json' }]) };
    globalThis.caches = {
      keys: vi.fn(async () => ['transformers-cache']),
      open: vi.fn(async () => mockCache),
    };

    const result = await isModelCached('gpt2');

    expect(result).toBe(true);
  });

  it('should match full model IDs without Xenova fallback', async () => {
    const mockCache = { keys: vi.fn(async () => [{ url: 'https://huggingface.co/acme/gpt2/resolve/main/config.json' }]) };
    globalThis.caches = {
      keys: vi.fn(async () => ['transformers-cache']),
      open: vi.fn(async () => mockCache),
    };

    const result = await isModelCached('acme/gpt2');

    expect(result).toBe(true);
  });
});

describe('loadModelToCache()', () => {
  it('should write files to the Cache API', async () => {
    const mockCache = { put: vi.fn() };
    const mockCaches = {
      keys: vi.fn(async () => ['transformers-cache']),
      open: vi.fn(async () => mockCache),
    };
    globalThis.caches = mockCaches;

    const files = {
      'config.json': new Uint8Array([1, 2, 3]),
      'vocab.json': new Uint8Array([4, 5, 6]),
    };

    await loadModelToCache('gpt2', files);

    expect(mockCaches.open).toHaveBeenCalledWith('transformers-cache');
    expect(mockCache.put).toHaveBeenCalledTimes(2);

    const [url0, response0] = mockCache.put.mock.calls[0];
    expect(url0).toContain('Xenova/gpt2');
    expect(url0).toContain('config.json');
    expect(response0.headers.get('content-length')).toBe('3');
  });

  it('should keep explicit model paths unchanged', async () => {
    const mockCache = { put: vi.fn() };
    const mockCaches = {
      keys: vi.fn(async () => ['transformers-cache']),
      open: vi.fn(async () => mockCache),
    };
    globalThis.caches = mockCaches;

    await loadModelToCache('acme/gpt2', {
      'config.json': new Uint8Array([1, 2, 3]),
    });

    const [url0] = mockCache.put.mock.calls[0];
    expect(url0).toContain('acme/gpt2');
    expect(url0).not.toContain('Xenova/acme/gpt2');
  });

  it('should preserve nested model paths in Cache API URLs', async () => {
    const mockCache = { put: vi.fn() };
    globalThis.caches = {
      keys: vi.fn(async () => ['transformers-cache']),
      open: vi.fn(async () => mockCache),
    };

    await loadModelToCache('gpt2', {
      'onnx/model_quantized.onnx': new Uint8Array([1, 2, 3]),
    });

    expect(mockCache.put).toHaveBeenCalledWith(
      'https://huggingface.co/Xenova/gpt2/resolve/main/onnx/model_quantized.onnx',
      expect.any(Response)
    );
  });
});

describe('clearModelCache()', () => {
  it('should be exposed globally', () => {
    expect(typeof clearModelCache).toBe('function');
  });

  it('should delete matching Cache API and IndexedDB entries', async () => {
    globalThis.caches = {
      keys: vi.fn(async () => ['transformers-cache', 'app-cache']),
      delete: vi.fn(async (name) => name === 'transformers-cache'),
    };
    globalThis.indexedDB = {
      databases: vi.fn(async () => [{ name: 'transformers-cache' }, { name: 'app-db' }]),
      deleteDatabase: vi.fn((name) => {
        const request = {};
        queueMicrotask(() => {
          if (request.onsuccess) {
            request.onsuccess({ target: { result: undefined } });
          }
        });
        return request;
      }),
    };

    const result = await clearModelCache();

    expect(globalThis.caches.delete).toHaveBeenCalledWith('transformers-cache');
    expect(globalThis.caches.delete).not.toHaveBeenCalledWith('app-cache');
    expect(globalThis.indexedDB.deleteDatabase).toHaveBeenCalledWith('transformers-cache');
    expect(result.deleted_caches).toEqual(['transformers-cache']);
    expect(result.deleted_databases).toContain('transformers-cache');
  });
});

describe('getCachedModels()', () => {
  beforeEach(() => vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('offline'); })));
  afterEach(() => vi.unstubAllGlobals());

  it('returns null when the Cache API is unavailable', async () => {
    vi.stubGlobal('caches', undefined);
    expect(await getCachedModels()).toBeNull();
  });

  it('groups Hub entries by model and revision with summed sizes', async () => {
    mockModelCaches({
      'transformers-cache': {
        [`${HUB}/Xenova/gpt2/resolve/main/config.json`]: 10,
        [`${HUB}/Xenova/gpt2/resolve/main/onnx/model.onnx`]: 90,
        [`${HUB}/Xenova/gpt2/resolve/v1/config.json`]: 5,
      },
      'app-cache': { [`${HUB}/acme/ignored/resolve/main/config.json`]: 1 },
    });

    expect(await getCachedModels()).toEqual([
      { model_id: 'Xenova/gpt2', revision: 'main', model_type: null, task: null, files: ['config.json', 'onnx/model.onnx'], file_sizes: { 'config.json': 10, 'onnx/model.onnx': 90 }, size: 100 },
      { model_id: 'Xenova/gpt2', revision: 'v1', model_type: null, task: null, files: ['config.json'], file_sizes: { 'config.json': 5 }, size: 5 },
    ]);
  });

  it('reports null size when a content-length header is missing', async () => {
    mockModelCaches({
      'transformers-cache': {
        [`${HUB}/Xenova/gpt2/resolve/main/config.json`]: 10,
        [`${HUB}/Xenova/gpt2/resolve/main/vocab.json`]: null,
      },
    });

    const [group] = await getCachedModels();
    expect(group.size).toBeNull();
    expect(group.file_sizes).toEqual({ 'config.json': 10, 'vocab.json': null });
  });

  it('reads the architecture from cached config.json and the task from the Hub', async () => {
    mockModelCaches({
      'transformers-cache': {
        [`${HUB}/Xenova/gpt2/resolve/main/config.json`]: [20, '{"model_type": "gpt2"}'],
        [`${HUB}/Xenova/bert/resolve/main/config.json`]: [3, 'not json'],
      },
    });
    fetch.mockImplementation(async (url) => url.endsWith('/gpt2')
      ? new Response(JSON.stringify({ pipeline_tag: 'text-generation' }))
      : new Response('', { status: 404 }));

    const [gpt2, bert] = await getCachedModels();
    expect(gpt2).toMatchObject({ model_type: 'gpt2', task: 'text-generation' });
    expect(bert).toMatchObject({ model_type: null, task: null });
    expect(fetch).toHaveBeenCalledWith(`${HUB}/api/models/Xenova/gpt2`, expect.objectContaining({ signal: expect.anything() }));
  });

  it('groups non-Hub entries under a null model', async () => {
    const url = 'https://example.test/files/models/Xenova/gpt2/config.json';
    mockModelCaches({ 'transformers-cache': { [url]: 3 } });

    expect(await getCachedModels()).toEqual([
      { model_id: null, revision: null, model_type: null, task: null, files: [url], file_sizes: { [url]: 3 }, size: 3 },
    ]);
  });
});

describe('clearModelCache(modelName)', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('deletes only entries of the resolved model across revisions', async () => {
    const stores = mockModelCaches({
      'transformers-cache': {
        [`${HUB}/Xenova/gpt2/resolve/main/config.json`]: 1,
        [`${HUB}/Xenova/gpt2/resolve/v1/config.json`]: 1,
        [`${HUB}/acme/gpt2/resolve/main/config.json`]: 1,
        [`${HUB}/Xenova/gpt2-large/resolve/main/config.json`]: 1,
      },
      'app-cache': { [`${HUB}/Xenova/gpt2/resolve/main/config.json`]: 1 },
    });
    const deleteDatabase = vi.fn();
    vi.stubGlobal('indexedDB', { deleteDatabase });

    const result = await clearModelCache('gpt2@v1');

    expect(result).toEqual({
      model_id: 'Xenova/gpt2',
      deleted_files: [
        `${HUB}/Xenova/gpt2/resolve/main/config.json`,
        `${HUB}/Xenova/gpt2/resolve/v1/config.json`,
      ],
    });
    expect((await stores['transformers-cache'].keys()).map(r => r.url)).toEqual([
      `${HUB}/acme/gpt2/resolve/main/config.json`,
      `${HUB}/Xenova/gpt2-large/resolve/main/config.json`,
    ]);
    expect(stores['app-cache'].delete).not.toHaveBeenCalled();
    expect(deleteDatabase).not.toHaveBeenCalled();
  });

  it('matches explicit model IDs exactly', async () => {
    mockModelCaches({
      'transformers-cache': {
        [`${HUB}/Xenova/gpt2/resolve/main/config.json`]: 1,
        [`${HUB}/acme/gpt2/resolve/main/config.json`]: 1,
      },
    });

    const result = await clearModelCache('acme/gpt2');

    expect(result.deleted_files).toEqual([`${HUB}/acme/gpt2/resolve/main/config.json`]);
  });
});
