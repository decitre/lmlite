// lmLite JS runtime

import { AudioRecorder, encodeWav, fetchWavSamples, mixChannels } from './audio.js';
import { PACKING_OFF, isWebGPUFailure, limitedHeap, loadWithBackendFallback } from './backend.js';
import { clearModelCache, getCachedModels, isModelCached, loadModelToCache } from './cache.js';
import { MEMORY_ERROR, loadFailure } from './errors.js';
import { getHostedModelBase, hostedModelBases, modelFilePathFromUrl, routeHostedModels } from './hosted.js';
import { getModelInfo, getModelLatestRevision, getModelTask } from './hub.js';
import { modelIdCandidates, resolveModelId } from './ids.js';
import { adoptImages, packImages, setImageSize, toRawImage } from './images.js';
import { loadOnnxModel } from './onnx.js';
import { cosineSimilarity, cosineSimilarityBatch } from './similarity.js';
import { AUDIO_INPUT_TASKS, DEFAULT_DTYPES, IMAGE_OUTPUT_TASKS, IMAGE_TASKS, SPEECH_TASKS, SUPPORTED_TASKS, taskDtypes, unsupportedTaskError } from './tasks.js';
import { loadTokenizer } from './tokenizer.js';
import { tokenRecorder, yieldBeforeEachStep } from './tokens.js';
import { loadTransformers, refreshTransformers } from './vendor.js';

class BrowserRuntime {
  constructor(config) {
    this.generatorModel = config.generator_model;
    this.embeddingModel = config.embedding_model;
    this.classificationModel = config.classification_model ?? null;
    this.task = config.task ?? null;
    this.taskModel = config.task_model ?? null;
    this.backend = (config.backend ?? 'wasm').toLowerCase();
    this.embeddingBackend = config.embedding_backend == null ? null : config.embedding_backend.toLowerCase();
    this.backendFallback = config.backend_fallback ?? true;
    this.imageSize = config.image_size ?? null;  // the shorter side the image processor of a task pipeline resizes to
    this.fallbackReason = null;  // why WebGPU was given up for WASM, if it was
    this.dtype = config.dtype ?? null;
    this.dtypeFallbacks = Array.isArray(config.dtype_fallbacks) ? config.dtype_fallbacks : null;
    // Optional explicit dtype for the embedding (feature-extraction) pipeline.
    // Pin it to make embeddings reproducible: a consumer that precomputes anchor
    // vectors offline must load the SAME quantization the browser runs, or the
    // cosines (and any margin/threshold tuned on them) drift. When null, the
    // feature-extraction pipeline keeps Transformers.js's default dtype.
    this.embeddingDtype = config.embedding_dtype ?? null;
    this.max_new_tokens = config.max_new_tokens ?? 50;
    this.return_full_text = config.return_full_text ?? true;
    this.temperature = config.temperature ?? 0.7;
    this.top_k = config.top_k ?? 50;
    this.do_sample = config.do_sample ?? true;
    this.hostedModelBase = config.hosted_model_base ?? null;
    this.hostedModels = config.hosted_models ?? [];

    this.generator = null;
    this.embedder = null;
    this.classifier = null;
    this.taskPipeline = null;
  }

  _resolveDtypes(defaultDtypes) {
    if (this.dtypeFallbacks && this.dtypeFallbacks.length > 0) {
      return this.dtypeFallbacks;
    }
    if (this.dtype) {
      return [this.dtype];
    }
    return defaultDtypes;
  }

  _isRecoverableDtypeError(message) {
    return (
      message.includes('Could not locate file') ||
      message.includes('404') ||
      message.includes('not found') ||
      message.includes("Can't create a session") ||
      message.includes('ERROR_CODE')
    );
  }

  async _loadPipelineWithDtypeFallback(pipelineFn, task, modelId, extraOptions, dtypes = DEFAULT_DTYPES) {
    let lastError;
    const tried = [];
    for (const dtype of this._resolveDtypes(dtypes)) {
      tried.push(dtype);
      try {
        return await pipelineFn(task, modelId, { ...extraOptions, dtype, ...(limitedHeap() ? { session_options: PACKING_OFF } : {}) });
      } catch (error) {
        const msg = String(error?.message ?? error);
        // Not out of memory: the next dtype is larger, so it cannot do better, and its error would hide this one.
        if (!MEMORY_ERROR.test(msg) && this._isRecoverableDtypeError(msg)) {
          console.warn(`dtype '${dtype}' not available for ${modelId}, trying next…`);
          lastError = error;
        } else {
          throw Object.assign(error, { dtypesTried: tried });
        }
      }
    }
    throw Object.assign(lastError, { dtypesTried: tried });
  }

  // Later models load on the backend an earlier one ended up on, and the reason is kept for the user.
  _useBackend(backend, reason) {
    this.backend = backend;
    this.fallbackReason = reason ?? this.fallbackReason;
  }

  async _release(name) {
    await this[name]?.dispose?.();
    this[name] = null;
  }

  async init(progressCallback = null) {
    const report = (model, status, file = '', loaded = 0, total = 0) => {
      if (progressCallback) {
        progressCallback(model, status, file, loaded, total);
      }
    };
    const onProgress = (model) => (progress) => {
      if (progress.status === 'progress' || progress.status === 'downloading') {
        report(model, 'progress', progress.file ?? '', progress.loaded ?? 0, progress.total ?? 0);
      } else if (progress.status === 'ready') {
        report(model, 'initializing');
      }
    };
    report('', 'initializing');
    const { pipeline, env } = await loadTransformers();

    if (!['wasm', 'webgpu'].includes(this.backend)) {
      throw new Error(
        `Invalid backend '${this.backend}'. Supported backends are 'wasm' and 'webgpu'.`
      );
    }

    if (this.embeddingBackend !== null && !['wasm', 'webgpu'].includes(this.embeddingBackend)) {
      throw new Error(
        `Invalid embedding_backend '${this.embeddingBackend}'. Supported backends are 'wasm' and 'webgpu'.`
      );
    }

    if (this.task !== null && !SUPPORTED_TASKS.includes(this.task)) {
      throw unsupportedTaskError(this.task);
    }
    if (this.task !== null && !this.taskModel) {
      throw new Error(`Task '${this.task}' requires a model.`);
    }

    env.allowLocalModels = Boolean(this.hostedModelBase);
    if (this.hostedModelBase) {
      env.localModelPath = this.hostedModelBase;
      for (const model of this.hostedModels) {
        hostedModelBases.set(model, this.hostedModelBase);
      }
      routeHostedModels(env);
    }
    env.useBrowserCache = true;
    console.log('Using browser cache (Hugging Face Cache API - Transformers.js v4)');
    const sourceOptions = (model) => this.hostedModels.includes(model)
      ? { local_files_only: true }
      : {};

    if (this.generatorModel) {
      let stage = 'load';
      try {
        const generatorModelId = resolveModelId(this.generatorModel).replace(/@main$/, '');
        report(generatorModelId, 'loading');
        console.log(`Loading text-generation model: ${generatorModelId}`);
        const { backend, reason } = await loadWithBackendFallback({
          device: this.backend,
          enabled: this.backendFallback,
          what: generatorModelId,
          load: async (device) => {
            stage = 'load';
            this.generator = await this._loadPipelineWithDtypeFallback(
              pipeline,
              "text-generation",
              generatorModelId,
              {
                device,
                ...sourceOptions(generatorModelId),
                progress_callback: onProgress(generatorModelId)
              }
            );
            yieldBeforeEachStep(this.generator.model);
            console.log(`Model loaded successfully: ${this.generatorModel}`);
            console.log(`Warming up model...`);
            report(generatorModelId, 'warming up');
            stage = 'warm up';
            await this.generator("test", { max_new_tokens: 1 });
            console.log(`Model warm-up complete`);
          },
          cleanup: () => this._release('generator'),  // the WebGPU buffers go before the second load
        });
        this._useBackend(backend, reason);
      } catch (error) {
        throw loadFailure({ stage, what: 'text-generation', model: this.generatorModel, backend: this.backend, error, env });
      }
    }

    if (this.embeddingModel) {
      try {
        const embeddingModelId = resolveModelId(this.embeddingModel).replace(/@main$/, '');
        report(embeddingModelId, 'loading');
        console.log(`Loading embedding model: ${embeddingModelId}`);
        // Embedding device selection is independent of the generation/classification backend.
        const embeddingOptions = {
          ...sourceOptions(embeddingModelId),
          progress_callback: onProgress(embeddingModelId),
        };
        // A pinned embedding dtype is exactly that dtype (an offline-precomputed vector set depends on it), independent
        // of the generator's `dtype` / `dtype_fallbacks`, so it does not go through _loadPipelineWithDtypeFallback and
        // never changes on a backend fallback. Without a pin Transformers.js chooses the dtype.
        if (this.embeddingDtype) {
          console.log(`Pinning embedding dtype: ${this.embeddingDtype}`);
        }
        const { value, backend, reason } = await loadWithBackendFallback({
          device: this.embeddingBackend,
          enabled: this.backendFallback,
          what: embeddingModelId,
          load: (device) => pipeline("feature-extraction", embeddingModelId, {
            ...embeddingOptions,
            ...(device === null ? {} : { device }),
            ...(this.embeddingDtype ? { dtype: this.embeddingDtype } : {}),
            ...(limitedHeap() ? { session_options: PACKING_OFF } : {}),
          }),
        });
        this.embedder = value;
        if (reason) {
          this.embeddingBackend = backend;
          this.fallbackReason = reason;
        }
        console.log(`Embedding model loaded successfully: ${this.embeddingModel}`);
      } catch (error) {
        throw new Error(
          `Failed to load embedding model '${this.embeddingModel}': ${error.message}`
        );
      }
    }

    if (this.classificationModel) {
      try {
        const classificationModelId = resolveModelId(this.classificationModel).replace(/@main$/, '');
        report(classificationModelId, 'loading');
        console.log(`Loading classification model: ${classificationModelId}`);
        const { value, backend, reason } = await loadWithBackendFallback({
          device: this.backend,
          enabled: this.backendFallback,
          what: classificationModelId,
          load: (device) => this._loadPipelineWithDtypeFallback(
            pipeline,
            "text-classification",
            classificationModelId,
            {
              device,
              ...sourceOptions(classificationModelId),
              progress_callback: onProgress(classificationModelId)
            }
          ),
        });
        this.classifier = value;
        this._useBackend(backend, reason);
        console.log(`Classification model loaded successfully: ${this.classificationModel}`);
      } catch (error) {
        throw new Error(
          `Failed to load classification model '${this.classificationModel}': ${error.message}`
        );
      }
    }

    if (this.task) {
      try {
        const taskModelId = resolveModelId(this.taskModel).replace(/@main$/, '');
        report(taskModelId, 'loading');
        console.log(`Loading ${this.task} model: ${taskModelId}`);
        const { value, backend, reason } = await loadWithBackendFallback({
          device: this.backend,
          enabled: this.backendFallback,
          what: taskModelId,
          load: (device) => this._loadPipelineWithDtypeFallback(
            pipeline,
            this.task,
            taskModelId,
            {
              device,
              ...sourceOptions(taskModelId),
              progress_callback: onProgress(taskModelId)
            },
            taskDtypes(device)
          ),
        });
        this.taskPipeline = value;
        if (this.imageSize !== null) {
          setImageSize(this.taskPipeline, this.imageSize, this.task);
        }
        this._useBackend(backend, reason);
        console.log(`${this.task} model loaded successfully: ${this.taskModel}`);
      } catch (error) {
        throw loadFailure({ stage: 'load', what: this.task, model: this.taskModel, backend: this.backend, error, env });
      }
    }
    report('', 'ready');
  }

  async exportModelFiles(modelName) {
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
        return await this._exportFromCacheAPI(modelName, modelId, modelCacheName);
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

  async _exportFromCacheAPI(modelName, modelId, cacheName) {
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
        return await this._exportViaPython(modelId, cacheName, modelRequests);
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

  async _exportViaPython(modelId, cacheName, modelRequests) {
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

  async dispose() {
    const errors = [];
    for (const name of ['generator', 'embedder', 'classifier', 'taskPipeline']) {
      const pipeline = this[name];
      if (pipeline === null) {
        continue;
      }
      try {
        await pipeline.dispose();
        this[name] = null;
      } catch (error) {
        errors.push(new Error(`Failed to dispose ${name}: ${String(error?.message ?? error)}`, { cause: error }));
      }
    }
    if (errors.length) {
      throw new AggregateError(errors, errors.map(error => error.message).join('; '));
    }
  }

  async generate(prompt, returnFullText = this.return_full_text, extra = {}) {
    if (!this.generator) {
      throw new Error("Generator model not initialized. Call init() first.");
    }
    if (this._generation?.cancelled) {
      // An interrupted generation stops after its current token; let it finish.
      await this._generation.done;
    }
    if (this._generation) {
      throw new Error("Another generation is running on this instance; await it or call cancel() first.");
    }
    // Claim the instance before awaiting anything, so cancel() during the import below is not lost.
    const generation = this._generation = { stopping_criteria: null, cancelled: false };
    const run = (async () => {
      try {
        const { InterruptableStoppingCriteria } = await loadTransformers();
        generation.stopping_criteria = new InterruptableStoppingCriteria();
        if (generation.cancelled) {
          generation.stopping_criteria.interrupt();
        }
        const call = () => this.generator(prompt, {
          max_new_tokens: this.max_new_tokens,
          return_full_text: returnFullText,
          temperature: this.temperature,
          top_k: this.top_k,
          do_sample: this.do_sample,
          ...extra,
          stopping_criteria: generation.stopping_criteria,
        });
        // A streamed run has already handed out tokens, and a cancelled one may be empty on purpose: no retry.
        const streamed = Object.keys(extra).length > 0;
        let output;
        try {
          output = await call();
        } catch (error) {
          if (this.backend !== 'webgpu' || !isWebGPUFailure(error)) {
            throw error;
          }
          refreshTransformers();
          if (!this.backendFallback || streamed) {
            throw error;
          }
          return await this._retryGeneratorOnWasm(String(error?.message ?? error), call);
        }
        if (this.backend === 'webgpu' && this.backendFallback && !streamed && !generation.cancelled && isEmptyResult(output)) {
          return await this._retryGeneratorOnWasm('WebGPU returned an empty result', call);
        }
        return output;
      } finally {
        this._generation = null;
      }
    })();
    generation.done = run.catch(() => {});

    try {
      const output = await run;
      return output[0].generated_text;
    } catch (error) {
      throw new Error(
        `Text generation failed: ${error.message}. ` +
        `This could be due to: ` +
        `(1) Model still downloading - wait and retry, ` +
        `(2) Memory constraints in browser, ` +
        `(3) ONNX Runtime error - try a different model like 'gpt2', ` +
        `(4) Model incompatibility with browser WASM environment.`
      );
    }
  }

  // A WebGPU generation that raised or returned nothing: free the generator, load the same model on WASM, run once
  // more. Later generations of this runtime stay on WASM.
  async _retryGeneratorOnWasm(reason, call) {
    console.warn(`WebGPU failed generating, using WASM: ${reason}`);
    try {
      await this._release('generator');
    } catch {
      // The failed generator is gone either way; a release error must not hide the retry.
    }
    try {
      const { pipeline } = await loadTransformers();
      const modelId = resolveModelId(this.generatorModel).replace(/@main$/, '');
      this.generator = await this._loadPipelineWithDtypeFallback(pipeline, 'text-generation', modelId, {
        device: 'wasm',
        ...(this.hostedModels.includes(modelId) ? { local_files_only: true } : {}),
      });
      yieldBeforeEachStep(this.generator.model);
      this._useBackend('wasm', reason);
      return await call();
    } catch (retryError) {
      retryError.message = `${retryError.message} (WebGPU had failed first: ${reason})`;
      throw retryError;
    }
  }

  // Stops the running generate()/chat()/stream after the current token (they return the partial text), or the
  // running runTasks() after the current batch (it returns the results so far).
  async cancel() {
    const generation = this._generation;
    const batches = this._batchRun;
    if (!generation && !batches) {
      return false;
    }
    if (batches) {
      batches.cancelled = true;
    }
    if (generation) {
      generation.cancelled = true;
      generation.stopping_criteria?.interrupt();  // null until the runtime has loaded
    }
    await Promise.all([generation?.done, batches?.done]);
    return true;
  }

  async chat(messages) {
    const input = this._chatInput(messages);
    const output = await this.generate(input, false);
    if (typeof input === 'string') {
      return output.trim();
    }
    const answer = Array.isArray(output) ? output.at(-1) : null;
    if (answer?.role !== 'assistant' || typeof answer.content !== 'string') {
      throw new Error("Chat pipeline returned an invalid assistant message.");
    }
    return answer.content.trim();
  }

  async chatStream(messages) {
    return this._stream(this._chatInput(messages));
  }

  async generateStream(prompt) {
    return this._stream(prompt);
  }

  async chatTokens(messages, alternatives = 1) {
    return this._stream(this._chatInput(messages), alternatives);
  }

  async generateTokens(prompt, alternatives = 1) {
    return this._stream(prompt, alternatives);
  }

  // Pull-based so both Python bridges can await chunks without JS→Python callbacks.
  // With `alternatives`, each chunk is a JSON token record instead of text.
  async _stream(input, alternatives = null) {
    if (!this.generator) {
      throw new Error("Generator model not initialized. Call init() first.");
    }
    const { TextStreamer } = await loadTransformers();
    const items = [];
    let wake = () => {};
    const push = (item) => {
      items.push(item);
      wake();
    };
    const extra = alternatives === null
      ? {
        streamer: new TextStreamer(this.generator.tokenizer, {
          skip_prompt: true,
          skip_special_tokens: true,
          callback_function: push,
        }),
      }
      : tokenRecorder(this.generator.tokenizer, alternatives, (record) => push(JSON.stringify(record)));
    this.generate(input, false, extra).then(() => push(''), push);
    return {
      // Resolves to the next nonempty chunk, '' once generation ends, or rejects with its error.
      read: async () => {
        while (!items.length) {
          await new Promise((resolve) => { wake = resolve; });
        }
        const item = items[0];
        if (typeof item !== 'string') {
          throw item;
        }
        if (item) {
          items.shift();
        }
        return item;
      },
    };
  }

  _chatInput(messages) {
    if (!this.generator) {
      throw new Error("Generator model not initialized. Call init() first.");
    }
    if (typeof messages === 'string') {
      messages = JSON.parse(messages);
    }
    if (!Array.isArray(messages) || messages.length === 0) {
      throw new TypeError("Chat requires a nonempty array of messages.");
    }
    const normalized = messages.map((message) => {
      if (message == null || typeof message !== 'object' ||
          typeof message.role !== 'string' || !message.role.trim() ||
          typeof message.content !== 'string') {
        throw new TypeError("Each chat message requires a nonempty string role and string content.");
      }
      return { role: message.role.toLowerCase(), content: message.content };
    });

    if (this.generator.tokenizer?.chat_template) {
      // The pipeline applies the tokenizer's template and avoids duplicate special tokens.
      return normalized;
    }

    return normalized.map(({ role, content }) => {
      const label = role === 'user' ? 'User' : role === 'assistant' ? 'Assistant' : role;
      return `${label}: ${content}\n`;
    }).join('') + 'Assistant:';
  }

  // A WebGPU embedding that raised or came back empty: free the embedder, load the model on WASM, run once more.
  async _retryEmbedderOnWasm(reason, call) {
    console.warn(`WebGPU failed embedding, using WASM: ${reason}`);
    try {
      await this._release('embedder');
    } catch {
      // The failed embedder is gone either way; a release error must not hide the retry.
    }
    try {
      const { pipeline } = await loadTransformers();
      const modelId = resolveModelId(this.embeddingModel).replace(/@main$/, '');
      this.embedder = await pipeline('feature-extraction', modelId, {
        device: 'wasm',
        ...(this.hostedModels.includes(modelId) ? { local_files_only: true } : {}),
        ...(this.embeddingDtype ? { dtype: this.embeddingDtype } : {}),
        ...(limitedHeap() ? { session_options: PACKING_OFF } : {}),
      });
      this.embeddingBackend = 'wasm';
      this.fallbackReason = reason;
      return await call();
    } catch (retryError) {
      retryError.message = `${retryError.message} (WebGPU had failed first: ${reason})`;
      throw retryError;
    }
  }

  // The same for a classifier, which loads on the runtime's backend.
  async _retryClassifierOnWasm(reason, call) {
    console.warn(`WebGPU failed classifying, using WASM: ${reason}`);
    try {
      await this._release('classifier');
    } catch {
      // The failed classifier is gone either way; a release error must not hide the retry.
    }
    try {
      const { pipeline } = await loadTransformers();
      const modelId = resolveModelId(this.classificationModel).replace(/@main$/, '');
      this.classifier = await this._loadPipelineWithDtypeFallback(pipeline, 'text-classification', modelId, {
        device: 'wasm',
        ...(this.hostedModels.includes(modelId) ? { local_files_only: true } : {}),
      });
      this._useBackend('wasm', reason);
      return await call();
    } catch (retryError) {
      retryError.message = `${retryError.message} (WebGPU had failed first: ${reason})`;
      throw retryError;
    }
  }

  async embed(text) {
    if (!this.embedder) {
      throw new Error("No embedding model configured");
    }

    // Return a single sentence embedding, not the raw per-token tensor.
    // Without `pooling`, feature-extraction returns the unpooled
    // [1, tokens, hidden] last_hidden_state; flattening that gives a vector
    // whose length scales with token count and which is not a sentence
    // representation, so nearest-neighbour ranking over it is unreliable. Mean
    // pooling (attention-mask weighted) collapses it to one fixed-dim sentence
    // vector, as sentence-embedding models such as multilingual-e5 expect.
    // `normalize: true` makes the returned `.data` unit-length so a consumer
    // doing a bare dot product gets cosine similarity; it only rescales and
    // does not change the ranking of a consumer that normalizes itself.
    const call = () => this.embedder(text, { pooling: "mean", normalize: true });
    let result;
    try {
      result = await call();
    } catch (error) {
      if (this.embeddingBackend !== 'webgpu' || !isWebGPUFailure(error)) {
        throw error;
      }
      refreshTransformers();
      if (!this.backendFallback) {
        throw error;
      }
      result = await this._retryEmbedderOnWasm(String(error?.message ?? error), call);
    }
    if (this.embeddingBackend === 'webgpu' && this.backendFallback && result.data.length === 0) {
      result = await this._retryEmbedderOnWasm('WebGPU returned an empty embedding', call);
    }
    return Array.from(result.data);
  }

  async classify(text, top_k = null) {
    if (!this.classifier) {
      throw new Error("No classification model configured");
    }

    const call = () => (top_k === null || top_k === undefined) ? this.classifier(text) : this.classifier(text, { top_k });
    let output;
    try {
      output = await call();
    } catch (error) {
      if (this.backend !== 'webgpu' || !isWebGPUFailure(error)) {
        throw error;
      }
      refreshTransformers();
      if (!this.backendFallback) {
        throw error;
      }
      return await this._retryClassifierOnWasm(String(error?.message ?? error), call);
    }
    if (this.backend === 'webgpu' && this.backendFallback && isEmptyResult(output)) {
      return await this._retryClassifierOnWasm('WebGPU returned an empty result', call);
    }
    return output;
  }

  async runTask(inputs, options = {}) {
    if (!this.taskPipeline) {
      throw new Error(this.task ? `${this.task} pipeline not initialized` : "No pipeline task configured");
    }
    // Options arrive as JSON so plain objects cross both Python browser bridges.
    if (typeof options === 'string') {
      options = JSON.parse(options);
    }
    options = options ?? {};
    if (AUDIO_INPUT_TASKS.includes(this.task) && typeof inputs === 'string' && typeof AudioContext === 'undefined') {
      // Kernels run in Web Workers, where Transformers.js cannot decode URLs without AudioContext.
      inputs = await fetchWavSamples(inputs);
    } else if (AUDIO_INPUT_TASKS.includes(this.task) && typeof inputs !== 'string' && !(inputs instanceof Float32Array)) {
      // Raw samples (e.g. a Python list or Float64Array) become the Float32Array audio input.
      inputs = Float32Array.from(inputs);
    }
    if (IMAGE_TASKS.includes(this.task)) {
      const isBatch = Array.isArray(inputs) && inputs[0] !== 'raw';
      inputs = isBatch ? await Promise.all(inputs.map(toRawImage)) : await toRawImage(inputs);
    }
    if (IMAGE_OUTPUT_TASKS.includes(this.task)) {
      const raw = options.as_array === true;  // pixels instead of a PNG; not a Transformers.js option
      delete options.as_array;
      return await packImages(await this._callTask(inputs, options), raw);
    }
    if (SPEECH_TASKS.includes(this.task)) {
      // [sampling rate, the float32 samples as raw bytes]: one buffer crosses the bridge, not one value per sample.
      const { audio, sampling_rate } = await this._callTask(inputs, options);
      return [sampling_rate, new Uint8Array(audio.buffer.slice(audio.byteOffset, audio.byteOffset + audio.byteLength))];
    }
    if (this.task === 'zero-shot-classification' || this.task === 'zero-shot-image-classification') {
      const labels = options.candidate_labels;
      delete options.candidate_labels;
      if (labels === undefined || labels === null) {
        throw new TypeError(`${this.task} requires candidate_labels.`);
      }
      return await this._callTask(inputs, labels, options);
    }
    if (this.task === 'image-feature-extraction') {
      // One plain list of floats per image. Many exports have no pooler layer, so by default take the
      // first (CLS) token of the last hidden state; `pool: true` asks the model for its pooled output.
      let features = (await this._callTask(inputs, options)).tolist();
      if (Array.isArray(features[0]?.[0])) {
        features = features.map(tokens => tokens[0]);
      }
      return Array.isArray(inputs) ? features : features[0];
    }
    const output = await this._callTask(inputs, options);
    // A single translation input returns one result, like the other tasks.
    if (this.task === 'translation' && !Array.isArray(inputs) && Array.isArray(output) && output.length === 1) {
      return output[0];
    }
    return output;
  }

  // Runs `inputs` in batches of `batchSize` inputs per task call, calling onProgress(done, total) after each batch.
  // With continueOnError, a failing batch is retried input by input and the failures are returned as
  // [index, message] pairs, with null in place of their results; otherwise the first error is thrown.
  // cancel() stops it after the current batch. Returns {results, errors, cancelled}, where results covers the
  // inputs run so far.
  async runTasks(inputs, batchSize = 8, options = {}, onProgress = null, continueOnError = false) {
    if (this._batchRun) {
      throw new Error("Another map() is running on this instance; await it or call cancel() first.");
    }
    if (typeof options === 'string') {
      options = JSON.parse(options);
    }
    const run = this._batchRun = { cancelled: false };
    run.done = new Promise((resolve) => { run.finish = resolve; });
    const total = inputs.length;
    // A list of numbers is one audio clip, speech synthesis takes one text, and an image result is one structure:
    // those tasks run one input per call.
    const oneAtATime = AUDIO_INPUT_TASKS.includes(this.task) || SPEECH_TASKS.includes(this.task)
      || IMAGE_OUTPUT_TASKS.includes(this.task);
    const size = oneAtATime ? 1 : Math.max(1, batchSize);
    const callBatch = async (items) => {
      const taskOptions = { ...options };  // runTask() consumes candidate_labels
      const output = oneAtATime
        ? [await this.runTask(items[0], taskOptions)]
        : await this.runTask(items, taskOptions);
      if (!Array.isArray(output) || output.length !== items.length) {
        throw new Error(`${this.task} returned ${Array.isArray(output) ? output.length : 'no list of'} results for ${items.length} inputs`);
      }
      return output;
    };
    const results = [];
    const errors = [];
    try {
      for (let start = 0; start < total && !run.cancelled; start += size) {
        const items = inputs.slice(start, start + size);
        try {
          results.push(...await callBatch(items));
        } catch (error) {
          if (!continueOnError) {
            throw error;
          }
          for (const [offset, item] of items.entries()) {
            try {
              results.push(...await callBatch([item]));
            } catch (itemError) {
              results.push(null);
              errors.push([start + offset, String(itemError?.message ?? itemError)]);
            }
          }
        }
        onProgress?.(results.length, total);
      }
      return { results, errors, cancelled: run.cancelled };
    } finally {
      this._batchRun = null;
      run.finish();
    }
  }

  async _callTask(...args) {
    let output;
    try {
      output = await this.taskPipeline(...args);
    } catch (error) {
      if (this.backend === 'webgpu' && isWebGPUFailure(error)) {
        refreshTransformers();
        if (this.backendFallback) {
          return await this._retryTaskOnWasm(String(error?.message ?? error), args);
        }
      }
      throw new Error(`${this.task} failed: ${String(error?.message ?? error)}`, { cause: error });
    }
    // Some adapters run without an error and return nothing (Adreno 6xx). A truly empty photo or silence costs one
    // more run on WASM, and WASM's answer is the one returned.
    if (this.backend === 'webgpu' && this.backendFallback && isEmptyResult(output)) {
      return await this._retryTaskOnWasm('WebGPU returned an empty result', args);
    }
    return output;
  }

  // A WebGPU run that raised or returned nothing: free the pipeline, load the same model on WASM (from the fresh
  // Transformers.js the caller asked for after an error), run once more. Later runs of this runtime stay on WASM.
  async _retryTaskOnWasm(reason, args) {
    console.warn(`WebGPU failed running ${this.task}, using WASM: ${reason}`);
    try {
      await this._release('taskPipeline');
    } catch {
      // The failed pipeline is gone either way; a release error must not hide the retry.
    }
    try {
      const { pipeline, RawImage } = await loadTransformers();
      args = args.map((arg) => adoptImages(arg, RawImage));
      const modelId = resolveModelId(this.taskModel).replace(/@main$/, '');
      this.taskPipeline = await this._loadPipelineWithDtypeFallback(pipeline, this.task, modelId, {
        device: 'wasm',
        ...(this.hostedModels.includes(modelId) ? { local_files_only: true } : {}),
      });
      if (this.imageSize !== null) {
        setImageSize(this.taskPipeline, this.imageSize, this.task);
      }
      this._useBackend('wasm', reason);
      return await this.taskPipeline(...args);
    } catch (retryError) {
      throw new Error(`${this.task} failed: ${String(retryError?.message ?? retryError)} (WebGPU had failed first: ${reason})`,
        { cause: retryError });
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

// --- Bare ONNX models ---

function createRuntime(config) {
  return new BrowserRuntime(config);
}

// --- Model info helpers ---

// --- expose to Python as globalThis.lmLite (critical) ---

// One namespace keeps the kernel's global scope clean.
globalThis.lmLite = {
  BrowserRuntime,
  createRuntime,
  // The names before the runtime covered more than language models; pages that call them keep working.
  BrowserLLM: BrowserRuntime,
  createLLM: createRuntime,
  isModelCached,
  loadModelToCache,
  clearModelCache,
  getCachedModels,
  cosineSimilarity,
  cosineSimilarityBatch,
  getModelLatestRevision,
  getHostedModelBase,
  getModelInfo,
  getModelTask,
  loadTokenizer,
  loadOnnxModel,
  AudioRecorder,
  encodeWav,
  mixChannels,
};

undefined;
