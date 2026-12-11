import { resolveModelId } from './ids.js';
import { DEFAULT_DTYPES, NON_TASK_PIPELINES, taskDtypes } from './tasks.js';
import { loadTransformers } from './vendor.js';

// Best-effort, pre-load view of the files a pipeline needs and whether the
// Transformers.js Cache API already holds them. Unknown values stay null/'unknown'.
// Without a task, the Hub's pipeline tag is used.
async function getModelInfo(modelName, task = null, backend = 'wasm', dtype = null) {
  const [modelId, revision = 'main'] = resolveModelId(modelName).split('@', 2);
  const info = {
    model_id: modelId, revision, task: task ?? null, backend, dtype: dtype ?? null,
    cache_status: 'unknown', download_bytes: null, files: [], error: null,
  };
  try {
    const { ModelRegistry, env } = await loadTransformers();
    env.useBrowserCache = true;
    if (!info.task) {
      info.task = await getModelTask(modelId);
      if (!info.task) {
        throw new Error(`No task found on the Hub for ${modelId}; pass task explicitly`);
      }
    }
    if (!info.dtype && info.task !== 'feature-extraction') {
      // Mirror _loadPipelineWithDtypeFallback; feature-extraction keeps the Transformers.js default.
      const available = await ModelRegistry.get_available_dtypes(modelId, { revision });
      const order = NON_TASK_PIPELINES.includes(info.task) ? DEFAULT_DTYPES : taskDtypes(backend);
      info.dtype = order.find(d => available.includes(d)) ?? null;
      if (!info.dtype) {
        throw new Error(`No ${order.join(', ')} ONNX weights found for ${modelId}`);
      }
    }
    const options = { revision, device: backend, ...(info.dtype ? { dtype: info.dtype } : {}) };
    const { files } = await ModelRegistry.is_pipeline_cached_files(info.task, modelId, options);
    info.files = files.map(({ file, cached }) => ({ name: file, size: null, cached }));
    if (typeof caches !== 'undefined') {
      const cachedCount = files.filter(f => f.cached).length;
      info.cache_status = cachedCount === files.length ? 'cached' : cachedCount ? 'partial' : 'not_cached';
    }
    // Sizes come from cached headers or a 1-byte range request; offline misses stay null.
    const sizes = await Promise.allSettled(
      files.map(({ file }) => ModelRegistry.get_file_metadata(modelId, file, { revision }))
    );
    sizes.forEach((result, i) => {
      info.files[i].size = result.value?.size ?? null;
    });
    if (info.files.every(f => f.size !== null)) {
      info.download_bytes = info.files.reduce((total, f) => total + f.size, 0);
    }
  } catch (error) {
    info.error = String(error?.message ?? error);
  }
  return info;
}

// --- Tokenize-only handles ---

async function fetchHubModel(modelId, timeoutMs = null) {
  try {
    const url = `https://huggingface.co/api/models/${modelId}`;
    const response = await fetch(url, timeoutMs ? { signal: AbortSignal.timeout(timeoutMs) } : undefined);
    if (!response.ok) {
      console.warn(`Failed to fetch model info: ${response.status} ${response.statusText}`);
      return null;
    }
    return await response.json();
  } catch (error) {
    console.warn(`Error fetching model info for ${modelId}:`, error);
    return null;
  }
}

async function getModelLatestRevision(modelId) {
  return (await fetchHubModel(modelId))?.sha || null;
}

// The Hub pipeline tag (e.g. 'text-generation'), or null offline or for untagged models.
async function getModelTask(modelName) {
  return (await fetchHubModel(resolveModelId(modelName).split('@')[0], 5000))?.pipeline_tag ?? null;
}

export { getModelInfo, getModelLatestRevision, getModelTask };
