import { PACKING_OFF, limitedHeap } from './backend.js';
import { MEMORY_ERROR } from './errors.js';
import { DEFAULT_DTYPES } from './tasks.js';

// The dtype a model loads in: `dtype`, else `dtype_fallbacks` in order, else the defaults of its kind.
function resolveDtypes({ dtype, dtypeFallbacks }, defaultDtypes) {
  if (dtypeFallbacks && dtypeFallbacks.length > 0) {
    return dtypeFallbacks;
  }
  if (dtype) {
    return [dtype];
  }
  return defaultDtypes;
}

function isRecoverableDtypeError(message) {
  return (
    message.includes('Could not locate file') ||
    message.includes('404') ||
    message.includes('not found') ||
    message.includes("Can't create a session") ||
    message.includes('ERROR_CODE')
  );
}

async function loadPipelineWithDtypeFallback(config, pipelineFn, task, modelId, extraOptions, dtypes = DEFAULT_DTYPES) {
  let lastError;
  const tried = [];
  for (const dtype of resolveDtypes(config, dtypes)) {
    tried.push(dtype);
    try {
      return await pipelineFn(task, modelId, { ...extraOptions, dtype, ...(limitedHeap() ? { session_options: PACKING_OFF } : {}) });
    } catch (error) {
      const msg = String(error?.message ?? error);
      // Not out of memory: the next dtype is larger, so it cannot do better, and its error would hide this one.
      if (!MEMORY_ERROR.test(msg) && isRecoverableDtypeError(msg)) {
        console.warn(`dtype '${dtype}' not available for ${modelId}, trying next…`);
        lastError = error;
      } else {
        throw Object.assign(error, { dtypesTried: tried });
      }
    }
  }
  throw Object.assign(lastError, { dtypesTried: tried });
}

export { loadPipelineWithDtypeFallback };
