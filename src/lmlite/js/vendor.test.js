import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import './index.js';

const vendored = vi.hoisted(() => {
  const loads = [];
  const envs = {};
  const make = (name) => () => {
    loads.push(name);
    const env = { backends: { onnx: { wasm: { wasmPaths: { mjs: 'https://cdn.example/a.mjs' } } } } };
    envs[name] = env;
    return { pipeline: async () => async () => [], env };
  };
  return { loads, envs, make };
});
vi.mock('https://example.test/demo/vendor/transformers/transformers.min.js', () => vendored.make('first')());
vi.mock('https://example.test/demo/vendor/transformers/transformers.min.js?fresh=1', () => vendored.make('fresh')());
// With the version of the site's files (version.txt), which the build writes.
vi.mock('https://example.test/demo/vendor/transformers/transformers.min.js?rev=abc123', () => vendored.make('versioned')());
vi.mock('https://example.test/demo/vendor/transformers/transformers.min.js?rev=abc123&fresh=1', () => vendored.make('versioned fresh')());
vi.mock('https://example.test/demo/vendor/transformers/ort.webgpu.min.mjs?rev=abc123', async () => {
  vendored.loads.push('versioned ort');
  return await import('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs');
});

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

describe('vendored Transformers.js', () => {
  it('imports a fresh Transformers.js after a WebGPU run fails, and only then, so a WASM load starts clean', async () => {
    vi.resetModules();  // the count of failures lives in the module: start this test from zero
    await import('./index.js');
    const Runtime = globalThis.lmLite.BrowserRuntime;
    const { pipeline } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2');
    pipeline.mockReset();
    pipeline.mockResolvedValue(vi.fn());
    const before = freshLoads.count;
    const gpu = new Runtime({ task: 'translation', task_model: 'org/t', backend: 'webgpu', backend_fallback: false });
    await gpu.init();

    gpu.taskPipeline = vi.fn(async () => { throw new Error('a bad input'); });
    await expect(gpu.runTask('hello', '{}')).rejects.toThrow('translation failed: a bad input');
    await new Runtime({ task: 'translation', task_model: 'org/t', backend: 'wasm' }).init();
    expect(freshLoads.count).toBe(before);  // a failure that is not WebGPU's changes nothing

    gpu.taskPipeline = vi.fn(async () => { throw new Error('failed to call OrtRun(): Failed to create a WebGPU compute pipeline'); });
    await expect(gpu.runTask('hello', '{}')).rejects.toThrow('translation failed');
    await new Runtime({ task: 'translation', task_model: 'org/t', backend: 'wasm' }).init();
    expect(freshLoads.count).toBe(before + 1);
  });

  it('imports the fresh copy of a self-hosted Transformers.js from the site too', async () => {
    vi.resetModules();
    vi.stubGlobal('location', new URL('https://example.test/demo/lab/index.html'));
    vi.stubGlobal('fetch', vi.fn(async () => new Response('', { status: 404 })));  // an older site: no version.txt
    await import('./index.js');
    const Runtime = globalThis.lmLite.BrowserRuntime;
    vendored.loads.length = 0;
    const gpu = new Runtime({ task: 'translation', task_model: 'org/t', backend: 'webgpu', backend_fallback: false });
    await gpu.init();
    gpu.taskPipeline = vi.fn(async () => { throw new Error('failed to call OrtRun(): Failed to create a WebGPU compute pipeline'); });
    await expect(gpu.runTask('hello', '{}')).rejects.toThrow('translation failed');
    await new Runtime({ task: 'translation', task_model: 'org/t', backend: 'wasm' }).init();

    expect(vendored.loads).toEqual(['first', 'fresh']);
  });

  it('puts the version of a site\'s files in the URL of each, with the fresh copy too, asking for it once', async () => {
    vi.resetModules();
    vi.stubGlobal('location', new URL('https://example.test/demo/lab/index.html'));
    const fetch = vi.fn(async () => new Response('abc123\n'));
    vi.stubGlobal('fetch', fetch);
    await import('./index.js');
    const { BrowserRuntime: Runtime, loadOnnxModel: loadModel } = globalThis.lmLite;
    vendored.loads.length = 0;
    const gpu = new Runtime({ task: 'translation', task_model: 'org/t', backend: 'webgpu', backend_fallback: false });
    await gpu.init();

    expect(fetch).toHaveBeenCalledWith('https://example.test/demo/vendor/transformers/version.txt', { cache: 'no-cache' });
    expect(vendored.envs.versioned.backends.onnx.wasm.wasmPaths.mjs).toBe('https://example.test/demo/vendor/transformers/a.mjs?rev=abc123');
    gpu.taskPipeline = vi.fn(async () => { throw new Error('failed to call OrtRun(): Failed to create a WebGPU compute pipeline'); });
    await expect(gpu.runTask('hello', '{}')).rejects.toThrow('translation failed');
    await new Runtime({ task: 'translation', task_model: 'org/t', backend: 'wasm' }).init();
    await loadModel(new Uint8Array([1, 2, 3]), 'wasm');

    expect(vendored.loads).toEqual(['versioned', 'versioned fresh', 'versioned ort']);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['says so when a site with a build cannot load its own Transformers.js', 'bad999\n', 1],
    ['stays quiet on a site that never had the files (no version.txt)', '', 0],
  ])('%s', async (_name, versionText, warnings) => {
    vi.resetModules();
    vi.stubGlobal('location', new URL('https://example.test/demo/lab/index.html'));
    vi.stubGlobal('fetch', vi.fn(async () => (versionText ? new Response(versionText) : new Response('', { status: 404 }))));
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {});
    await import('./index.js');
    // rev=bad999 has no vendored file, and without a version the plain URL of the first mock is not used here either
    vi.doMock('https://example.test/demo/vendor/transformers/transformers.min.js?rev=bad999', () => { throw new Error('404'); });
    await new globalThis.lmLite.BrowserRuntime({ task: 'translation', task_model: 'org/t', backend: 'wasm' }).init();

    const vendorWarnings = warn.mock.calls.filter(([text]) => String(text).includes('vendor/transformers/transformers.min.js'));
    expect(vendorWarnings).toHaveLength(warnings);
    warn.mockRestore();
  });
});
