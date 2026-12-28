// backend="chrome-prompt-api": Gemini Nano through Chrome's built-in Prompt API (globalThis.LanguageModel), which the
// browser downloads and manages. It stands in for the Transformers.js text-generation pipeline: the same call
// signature and result shape, so generate(), chat() and the streams work unchanged.

// Chrome asks every request to name its languages (it warns without). shortcut: English only, add a language option
// when someone needs another.
const ENGLISH = { expectedInputs: [{ type: 'text', languages: ['en'] }], expectedOutputs: [{ type: 'text', languages: ['en'] }] };

// The part of InterruptableStoppingCriteria the runtime uses, without loading Transformers.js.
class PromptApiStop {
  interrupted = false;
  interrupt() {
    this.interrupted = true;
    this.onInterrupt?.();
  }
}

// Temperature and top-k are fixed when a session is created; the API has no token limit, so max_new_tokens is ignored.
function promptApiGenerator(rt) {
  return Object.assign(async (input, { return_full_text, stopping_criteria, onChunk, responseConstraint }) => {
    const messages = typeof input === 'string' ? [{ role: 'user', content: input }] : input;
    const system = messages[0].role === 'system' ? messages.slice(0, 1) : [];
    const abort = new AbortController();
    stopping_criteria.onInterrupt = () => abort.abort();
    if (stopping_criteria.interrupted) {
      abort.abort();
    }
    const session = await LanguageModel.create({
      ...ENGLISH,
      temperature: rt.temperature,
      topK: rt.top_k,
      ...(system.length && { initialPrompts: system }),
      signal: abort.signal,
    });
    let text = '';
    try {
      const options = { signal: abort.signal, ...(responseConstraint && { responseConstraint }) };
      for await (const chunk of session.promptStreaming(messages.slice(system.length), options)) {
        text += chunk;
        onChunk?.(chunk);
      }
    } catch (error) {
      if (!abort.signal.aborted) {
        throw error;
      }  // cancelled: the text so far is the result
    } finally {
      session.destroy();
    }
    const generated = Array.isArray(input) ? [...input, { role: 'assistant', content: text }]
      : (return_full_text ? input : '') + text;
    return [{ generated_text: generated }];
  }, { dispose: async () => {} });
}

// 'missing' (no such API here), else Chrome's 'unavailable', 'downloadable', 'downloading' or 'available'. It starts no download.
async function promptApiAvailability() {
  if (!globalThis.LanguageModel) {
    return 'missing';
  }
  try {
    return await LanguageModel.availability(ENGLISH);
  } catch {
    return 'unavailable';
  }
}

async function initPromptApi(rt, report) {
  const model = rt.generatorModel;
  if (!globalThis.LanguageModel) {
    throw new Error(
      "backend='chrome-prompt-api' needs Chrome's built-in Prompt API (LanguageModel), which this browser does not have. " +
      "Use backend='wasm' or 'webgpu'."
    );
  }
  const availability = await LanguageModel.availability(ENGLISH);
  if (availability === 'unavailable') {
    throw new Error("Chrome's built-in model is unavailable on this device (see chrome://on-device-internals).");
  }
  report(model, 'loading');
  // Creating a session downloads the model if needed (Chrome asks for a user gesture, such as a click, to start that).
  const session = await LanguageModel.create({
    ...ENGLISH,
    temperature: rt.temperature,
    topK: rt.top_k,
    monitor: (monitor) => monitor.addEventListener('downloadprogress', ({ loaded }) => report(model, 'progress', 'gemini-nano', loaded, 1)),
  });
  session.destroy();
  rt.generator = promptApiGenerator(rt);
}

export { ENGLISH, PromptApiStop, initPromptApi, promptApiAvailability };
