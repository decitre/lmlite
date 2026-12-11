import { describe, it, expect, vi, afterEach } from 'vitest';
import { resolveModelId, modelIdCandidates, siteRoot } from './ids.js';

afterEach(() => { vi.unstubAllGlobals(); });

describe('model ids', () => {
  it('adds the default namespace to a bare name and keeps a full one', () => {
    expect(resolveModelId('gpt2')).toBe('Xenova/gpt2');
    expect(resolveModelId('org/model')).toBe('org/model');
    expect(resolveModelId(null)).toBe(null);
  });

  it('lists the resolved id and the name as given, once each', () => {
    expect(modelIdCandidates('gpt2')).toEqual(['Xenova/gpt2', 'gpt2']);
    expect(modelIdCandidates('org/model')).toEqual(['org/model']);
  });
});

describe('siteRoot()', () => {
  it.each([
    ['a lab page', 'https://example.test/demo/lab/index.html', 'https://example.test/demo/'],
    ['a page outside a site', 'https://example.test/other/page.html', null],
    ['a file URL', 'file:///tmp/lab/index.html', null],
  ])('%s', (_name, url, expected) => {
    vi.stubGlobal('location', new URL(url));
    expect(siteRoot()).toBe(expected);
  });

  it('is null without a location', () => {
    vi.stubGlobal('location', undefined);
    expect(siteRoot()).toBe(null);
  });
});
