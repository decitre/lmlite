import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import { getModelInfo, getModelTask } from './hub.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

describe('getModelInfo()', () => {
  const SIZES = { 'config.json': 10, 'onnx/model_quantized.onnx': 1000 };
  let registry;

  beforeEach(async () => {
    ({ ModelRegistry: registry } = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2'));
    registry.get_available_dtypes.mockReset().mockResolvedValue(['fp32', 'q8', 'q4']);
    registry.get_file_metadata.mockReset().mockImplementation(async (_id, file) => ({ exists: true, size: SIZES[file] }));
    registry.is_pipeline_cached_files.mockReset();
    vi.stubGlobal('caches', {});
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ pipeline_tag: 'text-generation' }))));
  });
  afterEach(() => vi.unstubAllGlobals());

  const cachedFlags = (...flags) => registry.is_pipeline_cached_files.mockResolvedValue({
    files: Object.keys(SIZES).map((file, i) => ({ file, cached: flags[i] })),
  });

  it.each([
    [[false, false], 'not_cached'],
    [[true, false], 'partial'],
    [[true, true], 'cached'],
  ])('reports cache flags %j as %s with total download size', async (flags, status) => {
    cachedFlags(...flags);
    const info = await getModelInfo('gpt2');

    expect(info).toMatchObject({
      model_id: 'Xenova/gpt2', revision: 'main', task: 'text-generation', backend: 'wasm',
      dtype: 'q8', cache_status: status, download_bytes: 1010, error: null,
    });
    expect(info.files[1]).toEqual({ name: 'onnx/model_quantized.onnx', size: 1000, cached: flags[1] });
    expect(registry.is_pipeline_cached_files).toHaveBeenCalledWith(
      'text-generation', 'Xenova/gpt2', { revision: 'main', device: 'wasm', dtype: 'q8' });
  });

  it('keeps an explicit dtype and revision and skips dtype discovery', async () => {
    cachedFlags(false, false);
    const info = await getModelInfo('org/m@v1', 'translation', 'webgpu', 'q4');

    expect(registry.get_available_dtypes).not.toHaveBeenCalled();
    expect(fetch).not.toHaveBeenCalled();
    expect(info).toMatchObject({ model_id: 'org/m', revision: 'v1', dtype: 'q4', backend: 'webgpu' });
    expect(registry.is_pipeline_cached_files).toHaveBeenCalledWith(
      'translation', 'org/m', { revision: 'v1', device: 'webgpu', dtype: 'q4' });
  });

  it('detects the task from the Hub pipeline tag when none is given', async () => {
    cachedFlags(false, false);
    fetch.mockResolvedValue(new Response(JSON.stringify({ pipeline_tag: 'feature-extraction' })));
    const info = await getModelInfo('org/embed');

    expect(info.task).toBe('feature-extraction');
    expect(String(fetch.mock.calls[0][0])).toBe('https://huggingface.co/api/models/org/embed');
    expect(registry.is_pipeline_cached_files.mock.calls[0][0]).toBe('feature-extraction');
  });

  it.each([
    ['no tag', async () => new Response('{}')],
    ['offline', async () => { throw new TypeError('Failed to fetch'); }],
  ])('reports a null task and an error when detection fails (%s)', async (_case, response) => {
    fetch.mockImplementation(response);
    const info = await getModelInfo('org/custom');

    expect(info).toMatchObject({ task: null, cache_status: 'unknown' });
    expect(info.error).toContain('No task found on the Hub for org/custom');
    expect(registry.is_pipeline_cached_files).not.toHaveBeenCalled();
  });

  it('prefers fp32 for a task on webgpu but not for generation', async () => {
    cachedFlags(true, true);
    expect((await getModelInfo('org/m', 'translation', 'webgpu')).dtype).toBe('fp32');
    expect((await getModelInfo('org/m', 'translation', 'wasm')).dtype).toBe('q8');
    expect((await getModelInfo('org/m', 'text-generation', 'webgpu')).dtype).toBe('q8');
  });

  it('leaves feature-extraction on the Transformers.js default dtype', async () => {
    cachedFlags(true, true);
    const info = await getModelInfo('org/embed', 'feature-extraction');

    expect(info.dtype).toBeNull();
    expect(registry.is_pipeline_cached_files.mock.calls[0][2]).not.toHaveProperty('dtype');
  });

  it('reports unknown sizes as null instead of guessing (offline)', async () => {
    cachedFlags(true, false);
    registry.get_file_metadata.mockImplementation(async (_id, file) => {
      if (file === 'config.json') return { exists: true, size: 10, fromCache: true };
      throw new TypeError('Failed to fetch');
    });
    const info = await getModelInfo('gpt2');

    expect(info.cache_status).toBe('partial');
    expect(info.files.map(f => f.size)).toEqual([10, null]);
    expect(info.download_bytes).toBeNull();
    expect(info.error).toBeNull();
  });

  it('reports unknown cache status when the Cache API is unavailable', async () => {
    vi.stubGlobal('caches', undefined);
    cachedFlags(false, false);
    expect((await getModelInfo('gpt2')).cache_status).toBe('unknown');
  });

  it('degrades to unknown with an error message when metadata cannot be fetched', async () => {
    registry.get_available_dtypes.mockRejectedValue(new Error('Could not locate file config.json'));
    const info = await getModelInfo('gpt2');

    expect(info).toMatchObject({ cache_status: 'unknown', download_bytes: null, files: [], dtype: null });
    expect(info.error).toContain('Could not locate file');
  });

  it('fails clearly when no default dtype is published', async () => {
    registry.get_available_dtypes.mockResolvedValue(['q4']);
    expect((await getModelInfo('gpt2')).error).toContain('No q8, int8, fp32 ONNX weights');
  });
});

describe('getModelTask()', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('returns the Hub pipeline tag for the resolved model, without the revision', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(JSON.stringify({ pipeline_tag: 'translation' }))));

    expect(await getModelTask('opus-mt-en-fr@v1')).toBe('translation');
    expect(fetch).toHaveBeenCalledWith(
      'https://huggingface.co/api/models/Xenova/opus-mt-en-fr', expect.objectContaining({ signal: expect.anything() }));
  });

  it.each([
    ['untagged', async () => new Response('{}')],
    ['missing', async () => new Response('', { status: 404 })],
    ['offline', async () => { throw new TypeError('Failed to fetch'); }],
  ])('returns null for %s models', async (_case, response) => {
    vi.stubGlobal('fetch', vi.fn(response));
    expect(await getModelTask('org/model')).toBeNull();
  });
});
