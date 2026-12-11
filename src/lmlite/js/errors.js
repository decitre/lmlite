import { TRANSFORMERS_VERSION } from './vendor.js';

// What the runtimes in this project report when they cannot allocate memory (WASM RangeError, ONNX Runtime
// allocation failures, the WebGPU buffer limit).
const MEMORY_ERROR = /out of memory|failed to allocate|bad_alloc/i;

// A fetch that failed, as the browsers word it: Safari "Load failed", Chrome "Failed to fetch", Firefox "NetworkError".
// Not anchored, because the runtime wraps them ("no available backend found. ERR: [wasm] TypeError: Failed to fetch"),
// so a runtime message that happens to contain "load failed" is taken for a fetch failure too.
const FETCH_ERROR = /load failed|failed to fetch|networkerror|fetch failed/i;

// The error for a model that failed to load or to warm up: it keeps the runtime's own message, and names the stage,
// the backend, the dtypes tried and the runtime versions, with advice that fits the failure.
function loadFailure({ stage, what, model, backend, error, env }) {
  const message = String(error?.message ?? error);
  const dtypes = error?.dtypesTried?.length ? `, dtype ${error.dtypesTried.join(' then ')}` : '';
  const onnxVersion = env?.backends?.onnx?.versions?.web;
  const runtime = `Transformers.js ${TRANSFORMERS_VERSION}${onnxVersion ? `, onnxruntime-web ${onnxVersion}` : ''}`;
  const advice = MEMORY_ERROR.test(message)
    ? 'The runtime ran out of memory, which usually means the model is too large for this browser or device, ' +
      'not that it is unsupported. Try a smaller model or dtype (for example q4), close other tabs, or reload the page to free memory.'
    : FETCH_ERROR.test(message)  // at any stage: a file is fetched while loading and again when the first token runs
      ? 'A file could not be fetched: a network error, a blocked request or a download the browser dropped, which says ' +
        "nothing about whether the model is supported. Check the connection and try again; the browser's network tab shows which file failed." +
        (backend === 'webgpu' ? " If it fails only with backend 'webgpu', try 'wasm'." : '')
      : stage === 'warm up'
        ? 'The model loaded but could not generate one token, so it may not be supported by this runtime or backend.'
        : `This model may not be supported by the current Transformers.js browser runtime or backend '${backend}'. ` +
          'Check the WebGPU guide and model/dtype availability in the Transformers.js docs before picking a model.';
  return new Error(`Failed to ${stage} ${what} model '${model}': ${message}. ${advice} (backend '${backend}'${dtypes}; ${runtime})`);
}

export { MEMORY_ERROR, FETCH_ERROR, loadFailure };
