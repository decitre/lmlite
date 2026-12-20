import { describe, it, expect, vi, afterEach } from 'vitest';
import { firefoxGenerationReason, isWebGPUFailure, loadWithBackendFallback } from './backend.js';

describe('isWebGPUFailure()', () => {
  it.each([
    ['a WebGPU error', new Error('no available backend found. ERR: [webgpu] Error: Too many storage buffers in shader'), true],
    ['a lost device', 'GPU device was lost', true],
    ['an out-of-memory error, which WASM shares', new Error('webgpu: std::bad_alloc'), false],
    ['a dropped download', new Error('webgpu model: Failed to fetch'), false],
    ['an unrelated error', new Error('translation failed: a bad input'), false],
  ])('%s', (_name, error, expected) => {
    expect(isWebGPUFailure(error)).toBe(expected);
  });
});

describe('firefoxGenerationReason()', () => {
  afterEach(() => vi.unstubAllGlobals());

  it.each([
    ['Firefox', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:162.0) Gecko/20100101 Firefox/162.0', true],
    ['Safari', 'Mozilla/5.0 (Macintosh) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.6 Safari/605.1.15', false],
    ['Chrome', 'Mozilla/5.0 (Linux; Android 10) AppleWebKit/537.36 Chrome/159.0.0.0 Mobile Safari/537.36', false],
  ])('%s', (_name, userAgent, expected) => {
    vi.stubGlobal('navigator', { userAgent });
    expect(Boolean(firefoxGenerationReason())).toBe(expected);
  });
});

describe('loadWithBackendFallback() with a reason to avoid WebGPU', () => {
  const run = (options) => {
    const load = vi.fn(async (device) => device);
    return loadWithBackendFallback({ what: 'm', load, ...options }).then((result) => ({ ...result, load }));
  };

  it('loads on WASM without trying WebGPU, and says why', async () => {
    const result = await run({ device: 'webgpu', enabled: true, avoid: 'too slow' });
    expect(result).toMatchObject({ backend: 'wasm', reason: 'too slow' });
    expect(result.load.mock.calls).toEqual([['wasm']]);
  });

  it('keeps WebGPU when fallback is off, so the user can still force it', async () => {
    const result = await run({ device: 'webgpu', enabled: false, avoid: 'too slow' });
    expect(result).toMatchObject({ backend: 'webgpu', reason: null });
  });

  it('does not touch a WASM load', async () => {
    const result = await run({ device: 'wasm', enabled: true, avoid: 'too slow' });
    expect(result).toMatchObject({ backend: 'wasm', reason: null });
  });
});
