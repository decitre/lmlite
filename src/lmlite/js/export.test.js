import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { exportModelFiles, exportViaPython } from './export.js';

const URL_A = 'https://huggingface.co/Xenova/gpt2/resolve/main/config.json';
const URL_B = 'https://huggingface.co/Xenova/gpt2/resolve/main/onnx/model.onnx';
const OTHER = 'https://huggingface.co/Xenova/bert/resolve/main/config.json';

const bytes = (...values) => new Uint8Array(values).buffer;
const fs = () => ({ FS: { mkdirTree: vi.fn(), writeFile: vi.fn() } });
const written = (pyodide) => pyodide.FS.writeFile.mock.calls.map(([path, data]) => [path, [...data]]);

function stubCaches(urls, names = ['transformers-cache']) {
  const cache = {
    keys: async () => urls.map((url) => ({ url })),
    match: async () => new Response(bytes(1, 2)),
  };
  vi.stubGlobal('caches', { keys: async () => names, open: async () => cache });
  return cache;
}

// An IndexedDB with the given entries in one store; `result` answers on the next microtask, as a request does.
function stubIndexedDB(entries) {
  const request = (result, fail) => {
    const req = { result, error: fail };
    queueMicrotask(() => (fail ? req.onerror() : req.onsuccess()));
    return req;
  };
  const store = {
    getAllKeys: () => request(Object.keys(entries)),
    get: (key) => request(entries[key]),
  };
  const db = { objectStoreNames: ['files'], close: vi.fn(), transaction: () => ({ objectStore: () => store }) };
  const empty = { objectStoreNames: [], close: vi.fn() };
  vi.stubGlobal('caches', { keys: async () => [] });
  vi.stubGlobal('indexedDB', {
    databases: async () => [{ name: 'mine' }],
    open: (name) => request(name === 'mine' ? db : empty, name === 'transformers_cache' ? new Error('no') : null),
  });
  return db;
}

beforeEach(() => {
  vi.spyOn(console, 'log').mockImplementation(() => {});
  vi.spyOn(console, 'warn').mockImplementation(() => {});
  vi.spyOn(console, 'error').mockImplementation(() => {});
  vi.stubGlobal('self', globalThis);
  vi.stubGlobal('indexedDB', { databases: async () => [] });
});

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe('exportModelFiles() from the Cache API', () => {
  it("writes the model's files under /drive/models, and no other model's", async () => {
    stubCaches([URL_A, URL_B, OTHER]);
    const pyodide = fs();
    vi.stubGlobal('pyodide', pyodide);
    expect(await exportModelFiles('gpt2')).toBe('Successfully exported 2 files to /drive/models/Xenova/gpt2');
    expect(written(pyodide)).toEqual([
      ['/drive/models/Xenova/gpt2/config.json', [1, 2]],
      ['/drive/models/Xenova/gpt2/onnx/model.onnx', [1, 2]],
    ]);
  });

  it('hands the bytes to Python when there is no Pyodide filesystem', async () => {
    stubCaches([URL_A]);
    const result = await exportModelFiles('gpt2');
    expect(result).toMatchObject({ success: true, model: 'Xenova/gpt2' });
    expect(result.files.map((file) => [file.filename, [...file.data]])).toEqual([['config.json', [1, 2]]]);
  });

  it('skips a request the cache no longer holds', async () => {
    const cache = stubCaches([URL_A]);
    cache.match = async () => undefined;
    expect((await exportViaPython('Xenova/gpt2', 'c', [{ url: URL_A }])).files).toEqual([]);
    vi.stubGlobal('pyodide', fs());
    expect(await exportModelFiles('gpt2')).toMatch(/exported 0 files/);
  });

  it('says when the model is not cached, or a directory or the cache fails', async () => {
    stubCaches([OTHER]);
    expect(await exportModelFiles('gpt2')).toMatch(/^Error: No cached files found for model 'Xenova\/gpt2'/);
    const cache = stubCaches([URL_A]);
    vi.stubGlobal('pyodide', { FS: { mkdirTree: () => { throw new Error('read only'); } } });
    expect(await exportModelFiles('gpt2')).toMatch(/^Error: Failed to create directory .*read only/);
    cache.keys = async () => { throw new Error('gone'); };
    expect(await exportModelFiles('gpt2')).toBe('Cache API export failed: gone');
  });
});

describe('exportModelFiles() from IndexedDB', () => {
  it('writes every stored format it knows and skips the others', async () => {
    const url = (name) => `https://huggingface.co/Xenova/gpt2/resolve/main/${name}`;
    const db = stubIndexedDB({
      [url('a')]: new Blob([bytes(1)]),
      [url('b')]: { blob: new Blob([bytes(2)]) },
      [url('c')]: bytes(3),
      [url('d')]: { data: bytes(4) },
      [url('e')]: { unknown: true },
      [url('f')]: null,
      [OTHER]: bytes(9),
    });
    const pyodide = fs();
    vi.stubGlobal('pyodide', pyodide);
    expect(await exportModelFiles('gpt2')).toBe('Successfully exported 4 files to /drive/models/Xenova/gpt2');
    expect(written(pyodide).map(([, data]) => data)).toEqual([[1], [2], [3], [4]]);
    expect(db.close).toHaveBeenCalled();
  });

  it('says what is missing: a database, the model, or Pyodide', async () => {
    stubIndexedDB({ [OTHER]: bytes(1) });
    expect(await exportModelFiles('gpt2')).toMatch(/^Error: No cached files found/);
    stubIndexedDB({ [URL_A]: bytes(1) });
    expect(await exportModelFiles('gpt2')).toBe('Error: Pyodide not available, cannot export to filesystem');
    vi.stubGlobal('indexedDB', { databases: async () => [], open: () => { throw new Error('blocked'); } });
    expect(await exportModelFiles('gpt2')).toMatch(/^Error: No model cache database found/);
    vi.stubGlobal('indexedDB', { databases: async () => { throw new Error('denied'); } });
    expect(await exportModelFiles('gpt2')).toBe('Export failed: denied');
  });
});
