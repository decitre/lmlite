import { ENGLISH, promptApiAvailability } from './promptapi.js';

// The page side of backend="chrome-prompt-api" in a JupyterLite kernel. The kernel runs in a Web Worker, which has no
// LanguageModel, so the widget runs the runtime here on the page and the kernel sends it calls as widget messages.
//
// Kernel to page: {op: 'init', id, config} | {op: 'run', id, method, args, stream} | {op: 'cancel'} | {op: 'dispose', id} | {op: 'availability', id}.
// Page to kernel: {ready: true} once it listens, then {id, progress}, {id, chunk}, {id, result}, {id, done: true} or {id, error}.

// `askClick()` resolves after a click: Chrome starts the model download only from a user gesture.
function attachPromptApiHost({ createRuntime, send, onMessage, askClick }) {
  let runtime = null;
  const handlers = {
    async init({ id, config }) {
      runtime = createRuntime({ ...config, backend: 'chrome-prompt-api' });
      const api = globalThis.LanguageModel;
      if (api && await api.availability(ENGLISH) !== 'available') {
        await askClick();
      }
      await runtime.init((model, status, file, loaded, total) => send({ id, progress: { model, status, file, loaded, total } }));
      send({ id, done: true });
    },
    async run({ id, method, args, stream }) {
      const result = await runtime[method](...args);
      if (!stream) {
        send({ id, result });
        return;
      }
      for (let chunk = await result.read(); chunk; chunk = await result.read()) {
        send({ id, chunk });
      }
      send({ id, done: true });
    },
    async availability({ id }) {
      send({ id, result: await promptApiAvailability() });
    },
    cancel: () => runtime?.cancel(),
    async dispose({ id }) {
      await runtime?.dispose();
      runtime = null;
      send({ id, done: true });
    },
  };
  onMessage(async (message) => {
    try {
      await handlers[message.op](message);
    } catch (error) {
      send({ id: message.id, error: String(error?.message ?? error) });
    }
  });
}

export { attachPromptApiHost };
