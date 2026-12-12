import { modelFilePathFromUrl } from './hosted.js';
import { modelIdCandidates, resolveModelId } from './ids.js';

async function exportModelFiles(modelName) {
  try {
    const modelId = resolveModelId(modelName);
    const modelCandidates = modelIdCandidates(modelName);
    console.log(`Starting export for model: ${modelId}`);

    // Check both Cache API and IndexedDB
    const cacheNames = await caches.keys();
    console.log('Available Cache API caches:', cacheNames);

    // List all IndexedDB databases to find the right one
    const databases = await indexedDB.databases();
    console.log('Available IndexedDB databases:', databases.map(db => db.name));

    // First try Cache API (Transformers.js v4 uses this)
    const modelCacheName = cacheNames.find(name =>
      name.includes('transformers') ||
      name.includes('huggingface') ||
      name.includes('onnx')
    );

    if (modelCacheName) {
      console.log(`Found model cache: ${modelCacheName}`);
      return await exportFromCacheAPI(modelName, modelId, modelCacheName);
    }

    // Try different possible database names for IndexedDB (older versions)
    const possibleDbNames = [
      'transformers-cache',
      'transformers_cache',
      'huggingface-assets',
      'transformers.js',
      ...databases.map(db => db.name)
    ];

    let db = null;
    let dbName = null;

    for (const name of possibleDbNames) {
      try {
        db = await new Promise((resolve, reject) => {
          const request = indexedDB.open(name);
          request.onsuccess = () => {
            if (request.result.objectStoreNames.length > 0) {
              resolve(request.result);
            } else {
              request.result.close();
              resolve(null);
            }
          };
          request.onerror = () => resolve(null);
        });
        if (db) {
          dbName = name;
          console.log(`Found database: ${dbName}`);
          break;
        }
      } catch (e) {
        console.log(`Database ${name} not found or empty`);
      }
    }

    if (!db) {
      console.error('No IndexedDB cache found. Available databases:', databases);
      return `Error: No model cache database found. Models may still be downloading or using a different cache mechanism.`;
    }

    console.log(`Object stores in ${dbName}:`, Array.from(db.objectStoreNames));

    const storeName = db.objectStoreNames[0];
    const transaction = db.transaction([storeName], 'readonly');
    const store = transaction.objectStore(storeName);

    const allKeys = await new Promise((resolve, reject) => {
      const request = store.getAllKeys();
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });

    console.log(`Total cached entries: ${allKeys.length}`);
    console.log(`Sample keys:`, allKeys.slice(0, 5));

    // Filter keys for this model
    const modelKeys = allKeys.filter(key =>
      modelCandidates.some(candidate => String(key).includes(candidate))
    );

    console.log(`Found ${modelKeys.length} cached files for ${modelId}`);

    if (modelKeys.length === 0) {
      return `Error: No cached files found for model '${modelId}'. Model may not be cached yet.`;
    }

    // Create directory for model files
    const pyodide = globalThis.pyodide;
    if (!pyodide) {
      return 'Error: Pyodide not available, cannot export to filesystem';
    }

    const modelDir = `/drive/models/${modelId}`;
    pyodide.FS.mkdirTree(modelDir);
    console.log(`Created directory: ${modelDir}`);

    let exportedCount = 0;

    // Export each file
    for (const key of modelKeys) {
      const data = await new Promise((resolve, reject) => {
        const request = store.get(key);
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
      });

      console.log(`Processing key: ${key}, data type:`, typeof data, data);

      if (data) {
        let arrayBuffer;

        // Handle different data formats
        if (data instanceof Blob) {
          arrayBuffer = await data.arrayBuffer();
        } else if (data.blob instanceof Blob) {
          arrayBuffer = await data.blob.arrayBuffer();
        } else if (data instanceof ArrayBuffer) {
          arrayBuffer = data;
        } else if (data.data instanceof ArrayBuffer) {
          arrayBuffer = data.data;
        } else {
          console.warn(`Unknown data format for key ${key}:`, data);
          continue;
        }

        const uint8Array = new Uint8Array(arrayBuffer);

        const filename = modelFilePathFromUrl(String(key), modelId);
        const filepath = `${modelDir}/${filename}`;
        pyodide.FS.mkdirTree(filepath.slice(0, filepath.lastIndexOf('/')));

        pyodide.FS.writeFile(filepath, uint8Array);
        console.log(`Exported: ${filepath} (${uint8Array.length} bytes)`);
        exportedCount++;
      }
    }

    db.close();

    const message = `Successfully exported ${exportedCount} files to ${modelDir}`;
    console.log(message);
    return message;

  } catch (error) {
    const errorMsg = `Export failed: ${error.message}`;
    console.error(errorMsg, error);
    return errorMsg;
  }
}

async function exportFromCacheAPI(modelName, modelId, cacheName) {
  try {
    const cache = await caches.open(cacheName);
    const requests = await cache.keys();
    const modelCandidates = modelIdCandidates(modelName);

    console.log(`Total cached requests: ${requests.length}`);

    // Filter for this model
    const modelRequests = requests.filter(req =>
      modelCandidates.some(candidate => req.url.includes(candidate))
    );

    console.log(`Found ${modelRequests.length} cached files for ${modelId}`);

    if (modelRequests.length === 0) {
      return `Error: No cached files found for model '${modelId}' in Cache API.`;
    }

    // Access Pyodide filesystem (in web worker context)
    // Try different ways to access pyodide
    let pyodide = null;
    try {
      pyodide = self.pyodide;
    } catch (e) {}

    if (!pyodide) {
      try {
        pyodide = globalThis.pyodide;
      } catch (e) {}
    }

    if (!pyodide) {
      console.error('Pyodide not found in self or globalThis');
      // Return data to Python side instead
      return await exportViaPython(modelId, cacheName, modelRequests);
    }

    console.log('Pyodide found, exporting via FS:', pyodide);

    const modelDir = `/drive/models/${modelId}`;

    // Create directory using Pyodide FS
    try {
      pyodide.FS.mkdirTree(modelDir);
      console.log(`Created directory: ${modelDir}`);
    } catch (e) {
      console.error('Failed to create directory:', e);
      return `Error: Failed to create directory ${modelDir}: ${e.message}`;
    }

    let exportedCount = 0;

    for (const request of modelRequests) {
      const response = await cache.match(request);
      if (response) {
        const arrayBuffer = await response.arrayBuffer();
        const uint8Array = new Uint8Array(arrayBuffer);

        const filename = modelFilePathFromUrl(request.url, modelId);

        const filepath = `${modelDir}/${filename}`;
        pyodide.FS.mkdirTree(filepath.slice(0, filepath.lastIndexOf('/')));
        pyodide.FS.writeFile(filepath, uint8Array);
        console.log(`Exported: ${filepath} (${uint8Array.length} bytes)`);
        exportedCount++;
      }
    }

    const message = `Successfully exported ${exportedCount} files to ${modelDir}`;
    console.log(message);
    return message;

  } catch (error) {
    const errorMsg = `Cache API export failed: ${error.message}`;
    console.error(errorMsg, error);
    return errorMsg;
  }
}

async function exportViaPython(modelId, cacheName, modelRequests) {
  // Export by returning data to Python side
  console.log('Exporting via Python side');

  const cache = await caches.open(cacheName);
  const files = [];

  for (const request of modelRequests) {
    const response = await cache.match(request);
    if (response) {
      const arrayBuffer = await response.arrayBuffer();
      const uint8Array = new Uint8Array(arrayBuffer);

      const filename = modelFilePathFromUrl(request.url, modelId);

      files.push({
        filename: filename,
        data: uint8Array
      });
    }
  }

  return {
    success: true,
    model: modelId,
    files: files
  };
}

export { exportModelFiles, exportViaPython };
