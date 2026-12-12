import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { loadOnnxModel } from './onnx.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());
vi.mock('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs', async () => (await import('./test-support.js')).ortMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

describe('bare ONNX models', () => {
  const ortUrl = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs';

  it('loads a session with the requested provider and describes it', async () => {
    const ort = await import(ortUrl);
    const bytes = new Uint8Array([1, 2, 3]);

    const model = await loadOnnxModel(bytes, 'webgpu');

    expect(ort.InferenceSession.create).toHaveBeenCalledWith(bytes, { executionProviders: ['webgpu'] });
    expect(ort.env.wasm.wasmPaths).toEqual({ mjs: 'a.mjs', wasm: 'a.wasm' });  // Transformers.js's own wasm files
    const info = JSON.parse(model.describe());
    expect(info).toMatchObject({ backend: 'webgpu', execution_provider: 'webgpu', size: 3 });
    expect(info.sha256).toHaveLength(64);
    expect(info.inputs).toEqual([{ name: 'x', dtype: 'float32', shape: ['batch', 3] }]);
  });

  describe('falling back from WebGPU', () => {
    const f16 = 'no available backend found. ERR: [webgpu] Error: Program Transpose requires f16 but the device does not support it';

    it('retries on wasm after a WebGPU-specific failure and says so', async () => {
      const ort = await import(ortUrl);
      ort.InferenceSession.create.mockRejectedValueOnce(new Error(f16));
      const bytes = new Uint8Array([1, 2, 3]);

      const info = JSON.parse((await loadOnnxModel(bytes, 'webgpu')).describe());

      expect(ort.InferenceSession.create.mock.calls.slice(-2).map(c => c[1].executionProviders)).toEqual([['webgpu'], ['wasm']]);
      expect(info).toMatchObject({ backend: 'wasm', execution_provider: 'wasm' });
      expect(info.backend_fallback_reason).toContain('requires f16');
    });

    describe('when a WebGPU run fails', () => {
      const broken = () => new Error('failed to call OrtRun(): Failed to create a WebGPU compute pipeline');
      const sessions = async (error) => {
        const ort = await import(ortUrl);
        const make = (run) => ({ ...ort.session, run, release: vi.fn(async () => {}) });
        const gpu = make(vi.fn(async () => { throw error; }));
        const wasm = make(vi.fn(ort.session.run));
        ort.InferenceSession.create.mockClear();
        ort.InferenceSession.create.mockResolvedValueOnce(gpu).mockResolvedValueOnce(wasm);
        return { ort, gpu, wasm };
      };
      const input = JSON.stringify([{ name: 'x', dtype: 'float32', dims: [1] }]);
      const buffers = () => [new Uint8Array(new Float32Array([2]).buffer)];

      it('runs it again on a WASM session of the same bytes, once, and says so', async () => {
        const { ort, gpu, wasm } = await sessions(broken());
        const bytes = new Uint8Array([1, 2, 3]);
        const model = await loadOnnxModel(bytes, 'webgpu');

        const [described, output] = await model.run(input, buffers());

        expect(new Float32Array(output.buffer)[0]).toBe(4);
        expect(JSON.parse(described)).toEqual([{ name: 'y', dtype: 'float32', dims: [1] }]);
        expect(gpu.release).toHaveBeenCalled();
        expect(ort.InferenceSession.create.mock.calls.map(c => c[1].executionProviders)).toEqual([['webgpu'], ['wasm']]);
        expect(ort.InferenceSession.create.mock.calls[1][0]).toEqual(bytes);
        expect(JSON.parse(model.describe())).toMatchObject({ backend: 'wasm', execution_provider: 'wasm' });
        expect(JSON.parse(model.describe()).backend_fallback_reason).toContain('compute pipeline');
        await model.run(input, buffers());
        expect(wasm.run).toHaveBeenCalledTimes(2);  // later runs stay on WASM
      });

      it('does not retry with backend_fallback false, or a failure that is not WebGPU\'s', async () => {
        const { ort } = await sessions(broken());
        const off = await loadOnnxModel(new Uint8Array([1]), 'webgpu', null, true, false);
        await expect(off.run(input, buffers())).rejects.toThrow('compute pipeline');
        expect(ort.InferenceSession.create).toHaveBeenCalledTimes(1);

        await ort.InferenceSession.create();  // the queued WASM session the first case did not use
        await sessions(new Error('a bad input'));
        const gpu = await loadOnnxModel(new Uint8Array([1]), 'webgpu');
        await expect(gpu.run(input, buffers())).rejects.toThrow('a bad input');
        expect(JSON.parse(gpu.describe()).backend).toBe('webgpu');
      });
    });

    it('uses wasm without an adapter, and not at all with backend_fallback false', async () => {
      const ort = await import(ortUrl);
      vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => null } });
      ort.InferenceSession.create.mockClear();

      const info = JSON.parse((await loadOnnxModel(new Uint8Array([1]), 'webgpu')).describe());
      expect(info).toMatchObject({ backend: 'wasm', backend_fallback_reason: 'no WebGPU adapter in this browser' });
      expect(ort.InferenceSession.create.mock.calls.map(c => c[1].executionProviders)).toEqual([['wasm']]);

      await loadOnnxModel(new Uint8Array([1]), 'webgpu', null, true, false);
      expect(ort.InferenceSession.create.mock.calls.at(-1)[1].executionProviders).toEqual(['webgpu']);
    });

    it('does not retry a failure that is not about WebGPU, or any wasm failure', async () => {
      const ort = await import(ortUrl);
      ort.InferenceSession.create.mockClear();
      ort.InferenceSession.create.mockRejectedValueOnce(new Error('Out of memory'));
      await expect(loadOnnxModel(new Uint8Array([1]), 'webgpu')).rejects.toThrow('Out of memory');
      ort.InferenceSession.create.mockRejectedValueOnce(new Error(f16));
      await expect(loadOnnxModel(new Uint8Array([1]), 'wasm')).rejects.toThrow('requires f16');
      expect(ort.InferenceSession.create).toHaveBeenCalledTimes(2);
    });
  });

  it('fetches a URL, runs on raw buffers and returns one buffer per output', async () => {
    vi.stubGlobal('caches', undefined);  // no Cache API: the model is fetched, not kept
    vi.stubGlobal('fetch', vi.fn(async () => new Response(new Uint8Array([9]))));
    const model = await loadOnnxModel('https://example.test/m.onnx');
    const input = new Uint8Array(new Float32Array([1, 2, 3]).buffer);

    const [meta, y] = await model.run(JSON.stringify([{ name: 'x', dtype: 'float32', dims: [1, 3] }]), [input]);

    expect(JSON.parse(meta)).toEqual([{ name: 'y', dtype: 'float32', dims: [1, 3] }]);
    expect([...new Float32Array(y.buffer)]).toEqual([2, 4, 6]);
    await expect(model.run(JSON.stringify([{ name: 'x', dtype: 'float128', dims: [1] }]), [input]))
      .rejects.toThrow("Unsupported dtype 'float128' for input 'x'");
    vi.unstubAllGlobals();
  });

  it('keeps URLs in the Cache API, serves repeats from it and checks sha256', async () => {
    const store = new Map();
    const cache = {
      match: vi.fn(async (url) => store.get(url)?.clone()),
      put: vi.fn(async (url, response) => { store.set(url, response); }),
      delete: vi.fn(async (url) => store.delete(url)),
    };
    vi.stubGlobal('caches', { open: vi.fn(async () => cache) });
    const fetchMock = vi.fn(async () => new Response(new Uint8Array([1, 2, 3])));
    vi.stubGlobal('fetch', fetchMock);
    const status = async (...args) => {
      const model = await loadOnnxModel('https://example.test/m.onnx', 'wasm', ...args);
      return JSON.parse(model.describe());
    };

    const first = await status();
    expect(first.cache_status).toBe('downloaded');
    expect((await status(first.sha256)).cache_status).toBe('cached');
    expect(fetchMock).toHaveBeenCalledTimes(1);

    expect((await status(null, false)).cache_status).toBeNull();  // cache off: fetched, not stored
    expect(fetchMock).toHaveBeenCalledTimes(2);

    await expect(status('0'.repeat(64))).rejects.toThrow('SHA-256 mismatch');  // stale entry dropped, refetched, rejected
    expect(cache.delete).toHaveBeenCalledWith('https://example.test/m.onnx');
    await expect(loadOnnxModel(new Uint8Array([1]), 'wasm', '0'.repeat(64))).rejects.toThrow('SHA-256 mismatch');
    vi.unstubAllGlobals();
  });

  it('reports a failed download and releases the session on dispose', async () => {
    vi.stubGlobal('caches', undefined);
    vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status: 404, statusText: 'Not Found' })));
    await expect(loadOnnxModel('https://example.test/missing.onnx')).rejects.toThrow('404 Not Found');
    vi.unstubAllGlobals();

    const ort = await import(ortUrl);
    const model = await loadOnnxModel(new Uint8Array([1]));
    await model.dispose();
    expect(ort.session.release).toHaveBeenCalled();
  });
});
