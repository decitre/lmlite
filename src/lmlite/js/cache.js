import { getModelInfo, getModelTask } from './hub.js';
import { modelIdCandidates, resolveModelId } from './ids.js';

async function isModelCached(modelName) {
  const cacheNames = await caches.keys();
  const candidates = modelIdCandidates(modelName);

  for (const cacheName of cacheNames) {
    const cache = await caches.open(cacheName);
    const requests = await cache.keys();

    const hasModel = requests.some((request) =>
      candidates.some(candidate => request.url.includes(candidate))
    );
    if (hasModel) {
      return true;
    }
  }

  return false;
}

async function loadModelToCache(modelName, files) {
  const cacheNames = await caches.keys();
  const modelId = resolveModelId(modelName);
  const cacheName = cacheNames.find(n =>
    n.includes('transformers') || n.includes('huggingface')
  ) || 'transformers-cache';

  const cache = await caches.open(cacheName);
  let count = 0;

  for (const [filename, data] of Object.entries(files)) {
    const url = `https://huggingface.co/${modelId}/resolve/main/${filename}`;
    await cache.put(url, new Response(data, {
      status: 200,
      // Content-Length lets getModelInfo() report sizes of injected files.
      headers: { 'Content-Type': 'application/octet-stream', 'Content-Length': String(data.byteLength ?? data.length) }
    }));
    console.log(`Cached: ${url} (${data.length} bytes)`);
    count++;
  }

  console.log(`Loaded ${count} files for ${modelId} into browser cache`);
}

async function modelCacheNames() {
  return (await caches.keys()).filter((name) => {
    const lowerName = name.toLowerCase();
    return lowerName.includes('transformers') || lowerName.includes('huggingface') || lowerName.includes('onnx');
  });
}

async function getCachedModels() {
  if (typeof caches === 'undefined') {
    return null;
  }
  const groups = new Map();
  for (const cacheName of await modelCacheNames()) {
    const cache = await caches.open(cacheName);
    for (const request of await cache.keys()) {
      const match = new URL(request.url).pathname.match(/^\/([^/]+\/[^/]+)\/resolve\/([^/]+)\/(.+)$/);
      const [modelId, revision, file] = match ? match.slice(1) : [null, null, request.url];
      const key = `${modelId}@${revision}`;
      if (!groups.has(key)) {
        groups.set(key, { model_id: modelId, revision, model_type: null, task: null, files: [], file_sizes: {}, size: 0 });
      }
      const group = groups.get(key);
      group.files.push(file);
      const response = await cache.match(request);
      const length = response?.headers.get('content-length');
      group.file_sizes[file] = length == null ? null : Number(length);
      group.size = group.size === null || length == null ? null : group.size + Number(length);
      if (modelId && file === 'config.json') {
        group.model_type = (await response.json().catch(() => null))?.model_type ?? null;
      }
    }
  }
  // The task comes from the Hub, so it stays null offline.
  await Promise.all([...groups.values()].filter(g => g.model_id).map(async (group) => {
    group.task = await getModelTask(group.model_id);
  }));
  return [...groups.values()];
}

async function clearModelCacheEntries(modelName) {
  // Exact prefix on the resolved ID only, so 'gpt2' never matches 'acme/gpt2'.
  const modelId = resolveModelId(modelName.split('@')[0]);
  const prefix = `/${modelId}/resolve/`;
  const deletedFiles = [];
  for (const cacheName of await modelCacheNames()) {
    const cache = await caches.open(cacheName);
    for (const request of await cache.keys()) {
      if (new URL(request.url).pathname.startsWith(prefix) && await cache.delete(request)) {
        deletedFiles.push(request.url);
      }
    }
  }
  return { model_id: modelId, deleted_files: deletedFiles };
}

async function clearModelCache(modelName = null) {
  if (modelName) {
    return clearModelCacheEntries(modelName);
  }
  const deletedCaches = [];
  const deletedDatabases = [];
  const knownDatabaseNames = ['transformers-cache', 'transformers_cache', 'huggingface-assets', 'transformers.js'];

  for (const cacheName of await modelCacheNames()) {
    if (await caches.delete(cacheName)) {
      deletedCaches.push(cacheName);
    }
  }

  const candidateDatabaseNames = new Set(knownDatabaseNames);
  if (typeof indexedDB.databases === 'function') {
    const runtimeDatabases = await indexedDB.databases();
    for (const db of runtimeDatabases) {
      if (db?.name) {
        candidateDatabaseNames.add(db.name);
      }
    }
  }

  for (const dbName of candidateDatabaseNames) {
    const lowerName = dbName.toLowerCase();
    if (
      lowerName.includes('transformers') ||
      lowerName.includes('huggingface') ||
      lowerName.includes('onnx')
    ) {
      await new Promise((resolve) => {
        const request = indexedDB.deleteDatabase(dbName);
        request.onsuccess = () => resolve();
        request.onerror = () => resolve();
        request.onblocked = () => resolve();
      });
      deletedDatabases.push(dbName);
    }
  }

  return {
    deleted_caches: deletedCaches,
    deleted_databases: deletedDatabases,
  };
}

// --- Model metadata and cache status ---

export { isModelCached, loadModelToCache, getCachedModels, clearModelCache };
