import { FETCH_ERROR, MEMORY_ERROR } from './errors.js';

// onnxruntime-web packs the weights of some operators when it creates a session, which needs a heap several times the
// size of the model. A browser that refuses a shared WebAssembly memory above 1 GB (an iPad running Safari did, #45)
// cannot grow that far: DistilGPT-2 q8, 85 MB, failed with std::bad_alloc, and it loads in 1 GB without packing, at the
// same speed. This has to be decided before the first load: a failed attempt leaves the heap used, and a retry fails too.
const PACKING_OFF = { extra: { session: { disable_prepacking: '1' } } };

let heapLimited = null;

function limitedHeap() {
  heapLimited ??= (() => {
    try {
      new WebAssembly.Memory({ initial: 1, maximum: 32768, shared: true });  // 2 GB, reserved and released at once
      return false;
    } catch (error) {
      return error instanceof RangeError;  // refused for its size; any other error means shared memory is not offered
    }
  })();
  return heapLimited;
}

// True when the browser has WebGPU and an adapter to run it on.
async function hasWebGPU() {
  try {
    return Boolean(await globalThis.navigator?.gpu?.requestAdapter());
  } catch {
    return false;
  }
}

// What the runtimes say when WebGPU itself is the problem: no adapter, a lost device, a shader or buffer limit
// ("Too many storage buffers", "exceeds maxBufferSize"), or "no available backend found. ERR: [webgpu] ...".
const WEBGPU_ERROR = /webgpu|gpu adapter|device (was )?lost|storage buffers?|shader|maxbuffersize|maxstoragebufferbindingsize/i;

// A failure that WASM may not share. Out-of-memory and fetch errors are not: they happen on both backends, and a retry
// would hide a dropped download or a model that is too large. Matched by wording, which is fragile.
function isWebGPUFailure(error) {
  const message = String(error?.message ?? error);
  return !MEMORY_ERROR.test(message) && !FETCH_ERROR.test(message) && WEBGPU_ERROR.test(message);
}

// Firefox generates at about 12 s per token on WebGPU, where WASM answers a prompt in about 0.5 s, and nothing fails
// that a retry could catch (#246). shortcut: every Firefox, measured on a Mac only; narrow it when Windows and Linux report (#174, #177).
const firefoxGenerationReason = () =>
  /Firefox\//.test(globalThis.navigator?.userAgent ?? '') ? 'WebGPU generation is very slow in Firefox (#246)' : null;

// Runs load(device). On 'webgpu', with `enabled`, a WebGPU-specific failure frees what the attempt left (cleanup) and
// runs load('wasm') once. `avoid` is a reason to skip WebGPU without trying it. Returns the value, the backend that
// ran and why it fell back (null if it did not).
async function loadWithBackendFallback({ device, enabled, what, load, cleanup = async () => {}, avoid = null }) {
  let skip = null;
  if (device === 'webgpu' && enabled) {
    skip = avoid ?? ((await hasWebGPU()) ? null : 'no WebGPU adapter in this browser');
  }
  if (skip) {
    console.warn(`WebGPU is not available for ${what}, using WASM: ${skip}`);
    return { value: await load('wasm'), backend: 'wasm', reason: skip };
  }
  try {
    return { value: await load(device), backend: device, reason: null };
  } catch (error) {
    if (device !== 'webgpu' || !enabled || !isWebGPUFailure(error)) {
      throw error;
    }
    const reason = String(error?.message ?? error);
    console.warn(`WebGPU failed for ${what}, using WASM: ${reason}`);
    try {
      await cleanup();
    } catch {
      // The failed attempt is gone either way; a release error must not hide the retry.
    }
    try {
      return { value: await load('wasm'), backend: 'wasm', reason };
    } catch (retryError) {
      retryError.message = `${retryError.message} (WebGPU had failed first: ${reason})`;
      throw retryError;
    }
  }
}

// No result, an empty list, or empty text: what a task returns when nothing ran. Other results (tensors, audio,
// images, labels) are never called empty.
function isEmptyResult(output) {
  if (output == null) {
    return true;
  }
  if (Array.isArray(output)) {
    return output.every(isEmptyResult);
  }
  const text = output.text ?? output.translation_text ?? output.generated_text ?? output.summary_text;
  return typeof text === 'string' && !text.trim();
}

export { hasWebGPU, isEmptyResult, PACKING_OFF, limitedHeap, isWebGPUFailure, loadWithBackendFallback, firefoxGenerationReason };
