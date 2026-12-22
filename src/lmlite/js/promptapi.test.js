import { describe, it, expect, vi, afterEach } from 'vitest';
import './index.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

afterEach(() => { vi.unstubAllGlobals(); });

const { BrowserRuntime } = globalThis.lmLite;

// A LanguageModel that streams "Hi", " there" and records how sessions were created.
function stubLanguageModel(chunks = ['Hi', ' there']) {
  const sessions = [];
  const LanguageModel = {
    availability: vi.fn(async () => 'available'),
    create: vi.fn(async (options) => {
      const session = {
        options,
        destroy: vi.fn(),
        promptStreaming: vi.fn(async function* (messages, { signal }) {
          for (const chunk of chunks) {
            await new Promise((resolve) => setTimeout(resolve));  // a real stream arrives in separate tasks
            if (signal.aborted) throw new DOMException('aborted', 'AbortError');
            yield chunk;
          }
        }),
      };
      sessions.push(session);
      return session;
    }),
  };
  vi.stubGlobal('LanguageModel', LanguageModel);
  return { LanguageModel, sessions };
}

async function load(config = {}) {
  const llm = new BrowserRuntime({ generator_model: 'gemini-nano', backend: 'chrome-prompt-api', ...config });
  await llm.init();
  return llm;
}

describe("backend='chrome-prompt-api'", () => {
  it('fails clearly in a browser without the Prompt API', async () => {
    vi.stubGlobal('LanguageModel', undefined);
    await expect(load()).rejects.toThrow(/built-in Prompt API/);
  });

  it('fails when the model is unavailable', async () => {
    const { LanguageModel } = stubLanguageModel();
    LanguageModel.availability.mockResolvedValue('unavailable');
    await expect(load()).rejects.toThrow(/unavailable/);
  });

  it('reports download progress while creating the first session', async () => {
    const { LanguageModel } = stubLanguageModel();
    LanguageModel.create.mockImplementationOnce(async ({ monitor }) => {
      const target = new EventTarget();
      monitor(target);
      target.dispatchEvent(Object.assign(new Event('downloadprogress'), { loaded: 0.5 }));
      return { destroy() {} };
    });
    const report = vi.fn();
    await new BrowserRuntime({ generator_model: 'gemini-nano', backend: 'chrome-prompt-api' }).init(report);
    expect(report).toHaveBeenCalledWith('gemini-nano', 'progress', 'gemini-nano', 0.5, 1);
    expect(report).toHaveBeenLastCalledWith('', 'ready', '', 0, 0);
  });

  it('generates, with the prompt in front unless return_full_text is off', async () => {
    stubLanguageModel();
    expect(await (await load()).generate('Say: ')).toBe('Say: Hi there');
    expect(await (await load({ return_full_text: false })).generate('Say: ')).toBe('Hi there');
  });

  it('chats with the system message as initial prompt and a fresh session per call', async () => {
    const { sessions } = stubLanguageModel();
    const llm = await load({ temperature: 0.2, top_k: 5 });
    const system = { role: 'system', content: 'Be brief.' };
    const user = { role: 'user', content: 'Hello' };
    expect(await llm.chat([system, user])).toBe('Hi there');
    const session = sessions.at(-1);
    expect(session.options).toMatchObject({ temperature: 0.2, topK: 5, initialPrompts: [system], expectedOutputs: [{ type: 'text', languages: ['en'] }] });
    expect(session.promptStreaming.mock.calls[0][0]).toEqual([user]);
    expect(session.destroy).toHaveBeenCalled();
  });

  it('streams chunks and refuses token probabilities', async () => {
    stubLanguageModel();
    const llm = await load();
    const stream = await llm.chatStream([{ role: 'user', content: 'Hello' }]);
    expect([await stream.read(), await stream.read(), await stream.read()]).toEqual(['Hi', ' there', '']);
    await expect(llm.chatTokens([{ role: 'user', content: 'Hello' }])).rejects.toThrow(/token probabilities/);
  });

  it('passes a JSON Schema to Chrome as responseConstraint, for chat, generation and streams', async () => {
    const { sessions } = stubLanguageModel();
    const llm = await load();
    const schema = { type: 'object', required: ['tool'] };
    const text = JSON.stringify(schema);
    const messages = [{ role: 'user', content: 'Hello' }];
    const options = () => sessions.at(-1).promptStreaming.mock.calls[0][1];
    for (const call of [() => llm.chat(messages, text), () => llm.generateConstrained('Hello', text)]) {
      await call();
      expect(options().responseConstraint).toEqual(schema);
    }
    expect(await llm.generateConstrained('Hello', text)).toBe('Hi there');  // no prompt: the result must parse
    for (const call of [() => llm.chatStream(messages, text), () => llm.generateStream('Hello', text)]) {
      const stream = await call();
      while (await stream.read()) { /* to the end */ }
      expect(options().responseConstraint).toEqual(schema);
    }
    await llm.chat(messages);
    expect(options()).not.toHaveProperty('responseConstraint');
  });

  it('passes on the error Chrome gives for a schema it does not support', async () => {
    const { LanguageModel } = stubLanguageModel();
    const llm = await load();
    LanguageModel.create.mockResolvedValueOnce({
      destroy: vi.fn(),
      promptStreaming: () => { throw new Error('NotSupportedError: bad schema'); },
    });
    await expect(llm.chat([{ role: 'user', content: 'Hello' }], '{"type": 1}')).rejects.toThrow(/bad schema/);
  });

  it('returns the text so far when cancelled', async () => {
    stubLanguageModel();
    const llm = await load();
    const stream = await llm.generateStream('Hello');
    expect(await stream.read()).toBe('Hi');
    await llm.cancel();
    expect(await stream.read()).toBe('');
  });

  it('returns nothing when it was interrupted before the call', async () => {
    stubLanguageModel();
    const llm = await load();
    const result = await llm.generator('Hello', { return_full_text: false, stopping_criteria: { interrupted: true } });
    expect(result).toEqual([{ generated_text: '' }]);
  });

  it('passes on an error that is not a cancellation', async () => {
    const { LanguageModel } = stubLanguageModel();
    const llm = await load();
    LanguageModel.create.mockResolvedValueOnce({
      destroy: vi.fn(),
      promptStreaming: () => { throw new Error('model crashed'); },
    });
    await expect(llm.generate('Hello')).rejects.toThrow(/model crashed/);
  });
});
