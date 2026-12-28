import { describe, it, expect, vi, afterEach } from 'vitest';
import './index.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

afterEach(() => { vi.unstubAllGlobals(); });

// A page with a LanguageModel that streams "Hi" and " there", and a kernel that sends messages to the host.
function setup({ availability = 'available' } = {}) {
  vi.stubGlobal('LanguageModel', {
    availability: vi.fn(async () => availability),
    create: vi.fn(async () => ({
      destroy() {},
      promptStreaming: async function* (messages, { signal }) {
        for (const chunk of ['Hi', ' there']) {
          await new Promise((resolve) => setTimeout(resolve, 150));  // slow enough to cancel between chunks
          if (signal.aborted) throw new DOMException('aborted', 'AbortError');
          yield chunk;
        }
      },
    })),
  });
  const sent = [];
  let handler;
  const clicks = [];
  globalThis.lmLite.attachPromptApiHost({
    send: (message) => sent.push(message),
    onMessage: (h) => { handler = h; },
    askClick: () => new Promise((resolve) => clicks.push(resolve)),
  });
  return { sent, clicks, kernel: (message) => handler(message), replies: (id) => sent.filter((m) => m.id === id) };
}

const config = { generator_model: 'gemini-nano', temperature: 0.5, top_k: 3 };

describe('attachPromptApiHost()', () => {
  it('creates the runtime and reports progress', async () => {
    const { kernel, replies } = setup();
    await kernel({ op: 'init', id: 1, config });
    const sent = replies(1);
    expect(sent.some((m) => m.progress?.status === 'initializing')).toBe(true);
    expect(sent.at(-1)).toEqual({ id: 1, done: true });
  });

  it('asks for a click when the model must be downloaded, and loads after it', async () => {
    const { kernel, clicks, replies } = setup({ availability: 'downloadable' });
    const init = kernel({ op: 'init', id: 1, config });
    await vi.waitFor(() => expect(clicks).toHaveLength(1));
    expect(replies(1)).toEqual([]);  // nothing loaded before the click
    clicks[0]();
    await init;
    expect(replies(1).at(-1)).toEqual({ id: 1, done: true });
  });

  it('returns the result of a call, and a stream chunk by chunk', async () => {
    const { kernel, replies } = setup();
    await kernel({ op: 'init', id: 1, config });
    await kernel({ op: 'run', id: 2, method: 'generate', args: ['Say: '] });
    expect(replies(2).at(-1)).toEqual({ id: 2, result: 'Say: Hi there' });
    await kernel({ op: 'run', id: 3, method: 'generateStream', args: ['Say: '], stream: true });
    expect(replies(3)).toEqual([
      { id: 3, chunk: 'Hi' }, { id: 3, chunk: ' there' }, { id: 3, done: true },
    ]);
  });

  it('cancels a stream, and disposes', async () => {
    const { kernel, replies } = setup();
    await kernel({ op: 'init', id: 1, config });
    const run = kernel({ op: 'run', id: 2, method: 'generateStream', args: ['Say: '], stream: true });
    await vi.waitFor(() => expect(replies(2).some((m) => m.chunk)).toBe(true));
    await kernel({ op: 'cancel' });
    await run;
    expect(replies(2).at(-1)).toEqual({ id: 2, done: true });
    expect(replies(2).filter((m) => m.chunk).length).toBeLessThan(2);
    await kernel({ op: 'dispose', id: 3 });
    expect(replies(3).at(-1)).toEqual({ id: 3, done: true });
  });

  it('reports availability without creating a session', async () => {
    const { kernel, replies } = setup({ availability: 'downloadable' });
    await kernel({ op: 'availability', id: 1 });
    expect(replies(1)).toEqual([{ id: 1, result: 'downloadable' }]);
    expect(LanguageModel.create).not.toHaveBeenCalled();
    vi.stubGlobal('LanguageModel', undefined);
    await kernel({ op: 'availability', id: 2 });
    expect(replies(2)).toEqual([{ id: 2, result: 'missing' }]);
  });

  it('getCapabilities() probes WebGPU, WASM and the Prompt API', async () => {
    setup();
    vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } });
    expect(await globalThis.lmLite.getCapabilities()).toEqual({ webgpu: true, wasm: true, prompt_api: 'available' });
    vi.stubGlobal('navigator', {});
    vi.stubGlobal('LanguageModel', { availability: async () => { throw new Error('blocked'); } });
    expect(await globalThis.lmLite.getCapabilities()).toEqual({ webgpu: false, wasm: true, prompt_api: 'unavailable' });
  });

  it('answers an error with its message', async () => {
    const { kernel, replies } = setup();
    vi.stubGlobal('LanguageModel', undefined);
    await kernel({ op: 'init', id: 1, config });
    expect(replies(1).at(-1).error).toMatch(/built-in Prompt API/);
    await kernel({ op: 'run', id: 2, method: 'chat', args: ['[]'] });  // the runtime is gone: a clear error
    expect(replies(2).at(-1).error).toBeTruthy();
  });
});
