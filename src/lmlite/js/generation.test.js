import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest';
import './index.js';

vi.mock('https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2', async () => (await import('./test-support.js')).transformersMock());

vi.mock('https://cdn.jsdelivr.net/npm/onnxruntime-web@1.2.3/dist/ort.webgpu.min.mjs', async () => (await import('./test-support.js')).ortMock());

// A browser with WebGPU, unless a test says otherwise.
beforeEach(() => { vi.stubGlobal('navigator', { gpu: { requestAdapter: async () => ({}) } }); });
afterEach(() => { vi.unstubAllGlobals(); });

const { BrowserRuntime } = globalThis.lmLite;

describe('BrowserRuntime.chat()', () => {
  it('parses JSON messages from either Python browser bridge', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat-model' });
    const messages = [{ role: 'user', content: 'Bonjour \u00e9\n"quoted" <|im_start|>' }];
    llm.generator = vi.fn(async (input) => [{
      generated_text: [...input, { role: 'assistant', content: 'Answer' }]
    }]);
    llm.generator.tokenizer = { chat_template: 'template' };
    expect(await llm.chat(JSON.stringify(messages))).toBe('Answer');
    expect(llm.generator.mock.calls[0][0]).toEqual(messages);
  });

  it.each(['{invalid', 'null', '{}', '[]'])('rejects invalid serialized messages %s', async (input) => {
    const llm = new BrowserRuntime({});
    llm.generator = vi.fn();
    await expect(llm.chat(input)).rejects.toThrow();
    expect(llm.generator).not.toHaveBeenCalled();
  });

  it('uses structured chat input when the loaded tokenizer has a template', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat-model', return_full_text: true });
    const messages = [
      { role: 'SYSTEM', content: 'Be helpful.' },
      { role: 'user', content: 'Hello' },
      { role: 'assistant', content: 'Hi' },
      { role: 'user', content: 'Explain embeddings' },
    ];
    llm.generator = vi.fn(async (input) => [{
      generated_text: [...input, { role: 'assistant', content: ' Embeddings represent meaning. Assistant: is a label. ' }]
    }]);
    llm.generator.tokenizer = { chat_template: 'model-specific template' };

    expect(await llm.chat(messages)).toBe('Embeddings represent meaning. Assistant: is a label.');
    expect(llm.generator).toHaveBeenCalledWith(
      [{ role: 'system', content: 'Be helpful.' }, ...messages.slice(1)],
      { max_new_tokens: 50, return_full_text: false, temperature: 0.7, top_k: 50, do_sample: true, stopping_criteria: expect.anything() }
    );
    expect(llm.return_full_text).toBe(true);
    expect(messages[0].role).toBe('SYSTEM');
  });

  it.each([true, false])('keeps generic formatting without a template, full text=%s', async (return_full_text) => {
    const llm = new BrowserRuntime({ generator_model: 'gpt2', return_full_text });
    llm.generator = vi.fn(async () => [{ generated_text: ' Answer with Assistant: inside. ' }]);
    llm.generator.tokenizer = { chat_template: null };

    expect(await llm.chat([
      { role: 'custom', content: 'Instructions' },
      { role: 'user', content: 'Hello' },
      { role: 'assistant', content: 'Hi' },
      { role: 'user', content: 'Continue' },
    ])).toBe('Answer with Assistant: inside.');
    expect(llm.generator.mock.calls[0][0]).toBe(
      'custom: Instructions\nUser: Hello\nAssistant: Hi\nUser: Continue\nAssistant:'
    );
    expect(llm.generator.mock.calls[0][1].return_full_text).toBe(false);
  });

  it('propagates template errors without retrying generic formatting', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    llm.generator = vi.fn(async () => { throw new Error('Unsupported system role'); });
    llm.generator.tokenizer = { chat_template: 'template' };
    await expect(llm.chat([{ role: 'system', content: 'Hello' }])).rejects.toThrow('Unsupported system role');
    expect(llm.generator).toHaveBeenCalledTimes(1);
  });

  it.each([[], null, [{}], [{ role: '', content: 'x' }], [{ role: 'user', content: 3 }]])(
    'rejects invalid messages %j', async (messages) => {
      const llm = new BrowserRuntime({});
      llm.generator = vi.fn();
      await expect(llm.chat(messages)).rejects.toThrow();
      expect(llm.generator).not.toHaveBeenCalled();
    }
  );

  it('rejects missing pipelines and malformed chat output', async () => {
    const llm = new BrowserRuntime({});
    await expect(llm.chat([{ role: 'user', content: 'Hi' }])).rejects.toThrow('Generator model not initialized');
    llm.generator = vi.fn(async () => [{ generated_text: 'unexpected string' }]);
    llm.generator.tokenizer = { chat_template: 'template' };
    await expect(llm.chat([{ role: 'user', content: 'Hi' }])).rejects.toThrow('invalid assistant message');
  });
});

describe('BrowserRuntime streaming and cancel()', () => {
  // Emits one token per macrotask and honours the stopping criteria like model.generate().
  function streamingGenerator(tokens) {
    const generator = vi.fn(async (input, { streamer, stopping_criteria }) => {
      let text = '';
      for (const token of tokens) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (stopping_criteria.interrupted) {
          break;
        }
        streamer?.put(token);
        text += token;
      }
      return [{ generated_text: Array.isArray(input) ? [...input, { role: 'assistant', content: text }] : text }];
    });
    generator.tokenizer = { chat_template: 'template' };
    return generator;
  }

  async function readAll(stream) {
    const chunks = [];
    for (let chunk; (chunk = await stream.read());) {
      chunks.push(chunk);
    }
    return chunks;
  }

  const messages = [{ role: 'user', content: 'Hi' }];

  it('streams chunks that join to the chat() answer', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    llm.generator = streamingGenerator([' Hello', ' there', '! ']);
    const stream = await llm.chatStream(JSON.stringify(messages));
    const chunks = await readAll(stream);
    expect(chunks).toEqual([' Hello', ' there', '! ']);
    expect(await stream.read()).toBe('');
    expect(chunks.join('').trim()).toBe(await llm.chat(messages));
    expect(llm.generator.mock.calls[0][1].return_full_text).toBe(false);
  });

  it('streams plain text generation without the prompt', async () => {
    const llm = new BrowserRuntime({ generator_model: 'gpt2', return_full_text: true });
    llm.generator = streamingGenerator(['a', 'b']);
    expect(await readAll(await llm.generateStream('prompt'))).toEqual(['a', 'b']);
    expect(llm.generator.mock.calls[0][1].return_full_text).toBe(false);
  });

  it('cancel() ends the stream early and leaves the instance reusable', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    llm.generator = streamingGenerator(['a', 'b', 'c', 'd']);
    expect(await llm.cancel()).toBe(false);
    const stream = await llm.chatStream(messages);
    expect(await stream.read()).toBe('a');
    expect(await llm.cancel()).toBe(true);
    expect((await readAll(stream)).length).toBeLessThan(3);
    expect(await llm.chat(messages)).toBe('abcd');
  });

  it('a new generation waits for a cancelled one instead of failing', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    llm.generator = streamingGenerator(['a', 'b', 'c']);
    const first = llm.chat(messages);
    await new Promise((resolve) => setTimeout(resolve, 0));
    llm.cancel();  // fire-and-forget, as Python does when a stream is closed early
    expect(await llm.chat(messages)).toBe('abc');
    expect((await first).length).toBeLessThan(3);
  });

  it('cancel() right after starting is not lost while the runtime loads', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    llm.generator = streamingGenerator(['a', 'b', 'c']);
    const first = llm.chat(messages);
    expect(await llm.cancel()).toBe(true);
    expect((await first).length).toBeLessThan(3);
    expect(await llm.chat(messages)).toBe('abc');
  });

  it('rejects concurrent generations and surfaces stream errors from read()', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    llm.generator = streamingGenerator(['a', 'b']);
    const first = llm.chat(messages);
    await new Promise((resolve) => setTimeout(resolve, 0));
    const second = await llm.chatStream(messages);
    await expect(second.read()).rejects.toThrow('Another generation is running');
    await expect(second.read()).rejects.toThrow('Another generation is running');
    expect(await first).toBe('ab');
  });

  it('rejects streaming without a generator', async () => {
    const llm = new BrowserRuntime({});
    await expect(llm.generateStream('x')).rejects.toThrow('Generator model not initialized');
    await expect(llm.chatStream(messages)).rejects.toThrow('Generator model not initialized');
  });
});

describe('BrowserRuntime token records', () => {
  // A vocabulary small enough to check probabilities by hand; 'é' spans two byte tokens.
  const vocab = ['<end>', ' Hello', ' world', '!', '\xC3', '\xA9'];
  const tokenizer = {
    decode: (ids, { skip_special_tokens = false } = {}) => {
      const text = ids.filter(id => !(skip_special_tokens && id === 0)).map(id => vocab[id]).join('');
      return text.replace('\xC3\xA9', 'é').replace(/[\xC3\xA9]$/, '�');
    },
  };

  // Each step feeds `logits` through the processors, picks the argmax, and streams it, like model.generate().
  function scriptedGenerator(steps) {
    const generator = vi.fn(async (input, { streamer, logits_processor, stopping_criteria }) => {
      streamer.put([[7n, 8n]]);  // the prompt
      for (const logits of steps) {
        await new Promise((resolve) => setTimeout(resolve, 0));
        if (stopping_criteria.interrupted) {
          break;
        }
        const processed = logits_processor.reduce((l, processor) => processor([], l), { data: Float32Array.from(logits) });
        const id = processed.data.indexOf(Math.max(...processed.data));
        streamer.put([[BigInt(id)]]);
      }
      streamer.end();
      return [{ generated_text: [...input, { role: 'assistant', content: '' }] }];
    });
    generator.tokenizer = { ...tokenizer, chat_template: 'template' };
    return generator;
  }

  async function records(stream) {
    const out = [];
    for (let chunk; (chunk = await stream.read());) {
      out.push(JSON.parse(chunk));
    }
    return out;
  }

  const messages = [{ role: 'user', content: 'Hi' }];
  const ln = Math.log;

  it('reports each token with its probability and the runner-up', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    llm.generator = scriptedGenerator([
      [-Infinity, ln(6), ln(3), ln(1), -Infinity, -Infinity],  // ' Hello' 0.6, runner-up ' world' 0.3
      [ln(1), ln(1), ln(8), -Infinity, -Infinity, -Infinity],  // ' world' 0.8
      [ln(9), ln(1), -Infinity, -Infinity, -Infinity, -Infinity],  // <end> is skipped
    ]);
    const tokens = await records(await llm.chatTokens(JSON.stringify(messages)));
    expect(tokens.map(t => t.text)).toEqual([' Hello', ' world']);
    expect(tokens[0].prob).toBeCloseTo(0.6);
    expect(tokens[0].alternatives).toHaveLength(1);
    expect(tokens[0].alternatives[0].text).toBe(' world');
    expect(tokens[0].alternatives[0].prob).toBeCloseTo(0.3);
    expect(tokens[1].prob).toBeCloseTo(0.8);
    expect(tokens[1].alternatives.map(a => a.text)).toEqual(['<end>']);  // ties keep vocabulary order
  });

  it('honours the number of alternatives and keeps split characters whole', async () => {
    const llm = new BrowserRuntime({ generator_model: 'gpt2' });
    llm.generator = scriptedGenerator([
      [-Infinity, -Infinity, ln(1), ln(2), ln(4), ln(3)],
      [-Infinity, ln(1), ln(2), ln(3), ln(1), ln(4)],
    ]);
    const tokens = await records(await llm.generateTokens('prompt', 2));
    expect(tokens.map(t => t.text)).toEqual(['', 'é']);
    expect(tokens[0].alternatives.map(a => a.text)).toEqual(['\uFFFD', '!']);  // a lone partial character decodes as U+FFFD
    expect(tokens.map(t => t.alternatives.length)).toEqual([2, 2]);
    expect(llm.generator.mock.calls[0][1].return_full_text).toBe(false);
    expect((await records(await llm.generateTokens('prompt', 0)))[1].alternatives).toEqual([]);
  });

  it('can be cancelled like text streams', async () => {
    const llm = new BrowserRuntime({ generator_model: 'org/chat' });
    const step = [-Infinity, ln(2), ln(1), -Infinity, -Infinity, -Infinity];
    llm.generator = scriptedGenerator([step, step, step, step]);
    const stream = await llm.chatTokens(messages);
    await stream.read();
    expect(await llm.cancel()).toBe(true);
    expect((await records(stream)).length).toBeLessThan(3);
  });
});

describe('BrowserRuntime.embed()', () => {
  let llm;

  beforeEach(() => {
    const config = { embedding_model: 'all-MiniLM-L6-v2' };
    llm = new BrowserRuntime(config);
  });

  it('should throw error if embedder not initialized', async () => {
    await expect(llm.embed('test')).rejects.toThrow('No embedding model configured');
  });

  it('should request a mean-pooled, L2-normalized sentence embedding', async () => {
    const mockEmbedding = [0.1, 0.2, 0.3];
    llm.embedder = vi.fn(async () => ({ data: mockEmbedding }));

    const result = await llm.embed('hello');

    // Must ask the pipeline to pool over tokens and normalize, otherwise it
    // returns the raw [1, tokens, hidden] last_hidden_state (see embed()).
    expect(llm.embedder).toHaveBeenCalledWith('hello', { pooling: 'mean', normalize: true });
    expect(result).toEqual(mockEmbedding);
  });

  it('pools to a flat sentence vector instead of the per-token tensor', async () => {
    // Mirror the real pipeline: without pooling it returns the unpooled
    // [1, tokens, hidden] last_hidden_state (flattened length = tokens*hidden);
    // with pooling it returns a single hidden-dim sentence vector. The mock
    // branches on the options so this test fails if embed() drops them -
    // independently of the toHaveBeenCalledWith assertion above.
    const HIDDEN = 4;
    const TOKENS = 3;
    const sentenceVector = Float32Array.from([0.5, -0.25, 0.75, 0.125]); // HIDDEN
    const tokenTensor = Float32Array.from(
      Array.from({ length: TOKENS * HIDDEN }, (_, i) => i / 16), // float32-exact
    );
    llm.embedder = vi.fn(async (_text, options) =>
      options?.pooling === 'mean'
        ? { data: sentenceVector }
        : { data: tokenTensor },
    );

    const result = await llm.embed('a longer phrase with several tokens');

    // Fixed-dim pooled vector, not the tokens*hidden flattened tensor.
    expect(result).toEqual([0.5, -0.25, 0.75, 0.125]);
    expect(result).toHaveLength(HIDDEN);
    expect(result).not.toHaveLength(TOKENS * HIDDEN);
  });
});
