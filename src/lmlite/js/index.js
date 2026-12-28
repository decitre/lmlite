// lmLite JS runtime

import { AudioRecorder, encodeWav, mixChannels } from './audio.js';
import { hasWebGPU, isEmptyResult, isWebGPUFailure } from './backend.js';
import { clearModelCache, getCachedModels, isModelCached, loadModelToCache } from './cache.js';
import { getHostedModelBase, hostedModelBases, routeHostedModels } from './hosted.js';
import { getModelInfo, getModelLatestRevision, getModelTask } from './hub.js';
import { resolveModelId } from './ids.js';
import { loadOnnxModel } from './onnx.js';
import { cosineSimilarity, cosineSimilarityBatch } from './similarity.js';
import { SUPPORTED_TASKS, unsupportedTaskError } from './tasks.js';
import { loadPipelineWithDtypeFallback } from './dtypes.js';
import { exportModelFiles, exportViaPython } from './export.js';
import { Classification } from './classification.js';
import { Embedding } from './embedding.js';
import { initGenerator, initTask } from './loaders.js';
import { PromptApiStop, initPromptApi, promptApiAvailability } from './promptapi.js';
import { attachPromptApiHost } from './promptapihost.js';
import { Task } from './task.js';
import { loadTokenizer } from './tokenizer.js';
import { tokenRecorder, yieldBeforeEachStep } from './tokens.js';
import { loadTransformers, refreshTransformers } from './vendor.js';

class BrowserRuntime {
  constructor(config) {
    this.generatorModel = config.generator_model;
    this.task = config.task ?? null;
    this.taskModel = config.task_model ?? null;
    this.backend = (config.backend ?? 'wasm').toLowerCase();
    this.backendFallback = config.backend_fallback ?? true;
    this.imageSize = config.image_size ?? null;  // the shorter side the image processor of a task pipeline resizes to
    this.fallbackReason = null;  // why WebGPU was given up for WASM, if it was
    this.dtype = config.dtype ?? null;
    this.dtypeFallbacks = Array.isArray(config.dtype_fallbacks) ? config.dtype_fallbacks : null;
    this.max_new_tokens = config.max_new_tokens ?? 50;
    this.return_full_text = config.return_full_text ?? true;
    this.temperature = config.temperature ?? 0.7;
    this.top_k = config.top_k ?? 50;
    this.do_sample = config.do_sample ?? true;
    this.hostedModelBase = config.hosted_model_base ?? null;
    this.hostedModels = config.hosted_models ?? [];

    this.generator = null;
    this.embedding = new Embedding(this, config);
    this.classification = new Classification(this, config);
    this.taskPipeline = null;
    this.tasks = new Task(this);
  }

  // The embedding pipeline and its backend are read and set by name (Python reads `embeddingBackend`).
  get embedder() { return this.embedding.pipeline; }
  set embedder(pipeline) { this.embedding.pipeline = pipeline; }
  get classifier() { return this.classification.pipeline; }
  set classifier(pipeline) { this.classification.pipeline = pipeline; }
  get embeddingBackend() { return this.embedding.backend; }
  set embeddingBackend(backend) { this.embedding.backend = backend; }

  _loadPipelineWithDtypeFallback(pipelineFn, task, modelId, extraOptions, dtypes) {
    return loadPipelineWithDtypeFallback(this, pipelineFn, task, modelId, extraOptions, dtypes);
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
    if (this.backend === 'chrome-prompt-api') {  // generation only, no Transformers.js
      await initPromptApi(this, report);
      report('', 'ready');
      return;
    }
    const { pipeline, env } = await loadTransformers();

    if (!['wasm', 'webgpu'].includes(this.backend)) {
      throw new Error(
        `Invalid backend '${this.backend}'. Supported backends are 'wasm' and 'webgpu'.`
      );
    }

    if (this.embedding.backend !== null && !['wasm', 'webgpu'].includes(this.embedding.backend)) {
      throw new Error(
        `Invalid embedding_backend '${this.embedding.backend}'. Supported backends are 'wasm' and 'webgpu'.`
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

    const load = { pipeline, env, report, onProgress, sourceOptions };
    if (this.generatorModel) {
      await initGenerator(this, load);
    }

    if (this.embedding.model) {
      await this.embedding.load(load);
    }

    if (this.classification.model) {
      await this.classification.load(load);
    }

    if (this.task) {
      await initTask(this, load);
    }
    report('', 'ready');
  }

  exportModelFiles(modelName) {
    return exportModelFiles(modelName);
  }

  _exportViaPython(modelId, cacheName, modelRequests) {
    return exportViaPython(modelId, cacheName, modelRequests);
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
        generation.stopping_criteria = this.backend === 'chrome-prompt-api' ? new PromptApiStop()
          : new (await loadTransformers()).InterruptableStoppingCriteria();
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
    const batches = this.tasks.batchRun;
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

  // A JSON Schema, as JSON text, for Chrome's responseConstraint; Python refuses it on other backends.
  _constraint(schema) {
    return schema ? { responseConstraint: JSON.parse(schema) } : {};
  }

  // Never with the prompt in front: the result has to parse as JSON.
  generateConstrained(prompt, schema) {
    return this.generate(prompt, false, this._constraint(schema));
  }

  async chat(messages, schema) {
    const input = this._chatInput(messages);
    const output = await this.generate(input, false, this._constraint(schema));
    if (typeof input === 'string') {
      return output.trim();
    }
    const answer = Array.isArray(output) ? output.at(-1) : null;
    if (answer?.role !== 'assistant' || typeof answer.content !== 'string') {
      throw new Error("Chat pipeline returned an invalid assistant message.");
    }
    return answer.content.trim();
  }

  async chatStream(messages, schema) {
    return this._stream(this._chatInput(messages), null, schema);
  }

  async generateStream(prompt, schema) {
    return this._stream(prompt, null, schema);
  }

  async chatTokens(messages, alternatives = 1) {
    return this._stream(this._chatInput(messages), alternatives);
  }

  async generateTokens(prompt, alternatives = 1) {
    return this._stream(prompt, alternatives);
  }

  // Pull-based so both Python bridges can await chunks without JS→Python callbacks.
  // With `alternatives`, each chunk is a JSON token record instead of text.
  async _stream(input, alternatives = null, schema) {
    if (!this.generator) {
      throw new Error("Generator model not initialized. Call init() first.");
    }
    const promptApi = this.backend === 'chrome-prompt-api';
    if (promptApi && alternatives !== null) {
      throw new Error("The Prompt API gives no token probabilities: use chat_stream() or generate_stream().");
    }
    const items = [];
    let wake = () => {};
    const push = (item) => {
      items.push(item);
      wake();
    };
    const extra = promptApi ? { onChunk: push, ...this._constraint(schema) } : alternatives === null
      ? {
        streamer: new (await loadTransformers()).TextStreamer(this.generator.tokenizer, {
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

    if (this.generator.tokenizer?.chat_template || this.backend === 'chrome-prompt-api') {
      // The pipeline applies the tokenizer's template and avoids duplicate special tokens.
      return normalized;
    }

    return normalized.map(({ role, content }) => {
      const label = role === 'user' ? 'User' : role === 'assistant' ? 'Assistant' : role;
      return `${label}: ${content}\n`;
    }).join('') + 'Assistant:';
  }

  embed(text) {
    return this.embedding.run(text);
  }

  classify(text, top_k = null) {
    return this.classification.run(text, top_k);
  }

  runTask(inputs, options) {
    return this.tasks.run(inputs, options);
  }

  runTasks(...args) {
    return this.tasks.runAll(...args);
  }

  _callTask(...args) {
    return this.tasks.call(...args);
  }

  get _batchRun() { return this.tasks.batchRun; }
}

// --- Bare ONNX models ---

function createRuntime(config) {
  return new BrowserRuntime(config);
}

// --- Model info helpers ---

// What this thread (a kernel's worker, or a page) can run on. Nothing is loaded or downloaded.
async function getCapabilities() {
  return {
    webgpu: await hasWebGPU(),
    wasm: typeof globalThis.WebAssembly === 'object',
    prompt_api: await promptApiAvailability(),
  };
}

// --- expose to Python as globalThis.lmLite (critical) ---

// One namespace keeps the kernel's global scope clean.
globalThis.lmLite = {
  BrowserRuntime,
  createRuntime,
  // The names before the runtime covered more than language models; pages that call them keep working.
  BrowserLLM: BrowserRuntime,
  createLLM: createRuntime,
  attachPromptApiHost: (options) => attachPromptApiHost({ createRuntime, ...options }),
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
  getCapabilities,
  loadTokenizer,
  loadOnnxModel,
  AudioRecorder,
  encodeWav,
  mixChannels,
};

undefined;
