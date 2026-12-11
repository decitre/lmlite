import { describe, it, expect } from 'vitest';
import { isWebGPUFailure } from './backend.js';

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
