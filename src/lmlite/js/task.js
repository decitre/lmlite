import { fetchWavSamples } from './audio.js';
import { isEmptyResult, isWebGPUFailure } from './backend.js';
import { resolveModelId } from './ids.js';
import { adoptImages, packImages, setImageSize, toRawImage } from './images.js';
import { AUDIO_INPUT_TASKS, IMAGE_OUTPUT_TASKS, IMAGE_TASKS, SPEECH_TASKS } from './tasks.js';
import { loadTransformers, refreshTransformers } from './vendor.js';

// Runs the task pipeline of a runtime (`rt`, which holds `taskPipeline`): one call, or a cancellable batch run, with the
// WebGPU-to-WASM retry.
class Task {
  constructor(rt) {
    this.rt = rt;
    this.batchRun = null;
  }

  async run(inputs, options = {}) {
    if (!this.rt.taskPipeline) {
      throw new Error(this.rt.task ? `${this.rt.task} pipeline not initialized` : "No pipeline task configured");
    }
    // Options arrive as JSON so plain objects cross both Python browser bridges.
    if (typeof options === 'string') {
      options = JSON.parse(options);
    }
    options = options ?? {};
    if (AUDIO_INPUT_TASKS.includes(this.rt.task) && typeof inputs === 'string' && typeof AudioContext === 'undefined') {
      // Kernels run in Web Workers, where Transformers.js cannot decode URLs without AudioContext.
      inputs = await fetchWavSamples(inputs);
    } else if (AUDIO_INPUT_TASKS.includes(this.rt.task) && typeof inputs !== 'string' && !(inputs instanceof Float32Array)) {
      // Raw samples (e.g. a Python list or Float64Array) become the Float32Array audio input.
      inputs = Float32Array.from(inputs);
    }
    if (IMAGE_TASKS.includes(this.rt.task)) {
      const isBatch = Array.isArray(inputs) && inputs[0] !== 'raw';
      inputs = isBatch ? await Promise.all(inputs.map(toRawImage)) : await toRawImage(inputs);
    }
    if (IMAGE_OUTPUT_TASKS.includes(this.rt.task)) {
      const raw = options.as_array === true;  // pixels instead of a PNG; not a Transformers.js option
      delete options.as_array;
      return await packImages(await this.call(inputs, options), raw);
    }
    if (SPEECH_TASKS.includes(this.rt.task)) {
      // [sampling rate, the float32 samples as raw bytes]: one buffer crosses the bridge, not one value per sample.
      const { audio, sampling_rate } = await this.call(inputs, options);
      return [sampling_rate, new Uint8Array(audio.buffer.slice(audio.byteOffset, audio.byteOffset + audio.byteLength))];
    }
    if (this.rt.task === 'zero-shot-classification' || this.rt.task === 'zero-shot-image-classification') {
      const labels = options.candidate_labels;
      delete options.candidate_labels;
      if (labels === undefined || labels === null) {
        throw new TypeError(`${this.rt.task} requires candidate_labels.`);
      }
      return await this.call(inputs, labels, options);
    }
    if (this.rt.task === 'image-feature-extraction') {
      // One plain list of floats per image. Many exports have no pooler layer, so by default take the
      // first (CLS) token of the last hidden state; `pool: true` asks the model for its pooled output.
      let features = (await this.call(inputs, options)).tolist();
      if (Array.isArray(features[0]?.[0])) {
        features = features.map(tokens => tokens[0]);
      }
      return Array.isArray(inputs) ? features : features[0];
    }
    const output = await this.call(inputs, options);
    // A single translation input returns one result, like the other tasks.
    if (this.rt.task === 'translation' && !Array.isArray(inputs) && Array.isArray(output) && output.length === 1) {
      return output[0];
    }
    return output;
  }

  // Runs `inputs` in batches of `batchSize` inputs per task call, calling onProgress(done, total) after each batch.
  // With continueOnError, a failing batch is retried input by input and the failures are returned as
  // [index, message] pairs, with null in place of their results; otherwise the first error is thrown.
  // cancel() stops it after the current batch. Returns {results, errors, cancelled}, where results covers the
  // inputs run so far.
  async runAll(inputs, batchSize = 8, options = {}, onProgress = null, continueOnError = false) {
    if (this.batchRun) {
      throw new Error("Another map() is running on this instance; await it or call cancel() first.");
    }
    if (typeof options === 'string') {
      options = JSON.parse(options);
    }
    const run = this.batchRun = { cancelled: false };
    run.done = new Promise((resolve) => { run.finish = resolve; });
    const total = inputs.length;
    // A list of numbers is one audio clip, speech synthesis takes one text, and an image result is one structure:
    // those tasks run one input per call.
    const oneAtATime = AUDIO_INPUT_TASKS.includes(this.rt.task) || SPEECH_TASKS.includes(this.rt.task)
      || IMAGE_OUTPUT_TASKS.includes(this.rt.task);
    const size = oneAtATime ? 1 : Math.max(1, batchSize);
    const callBatch = async (items) => {
      const taskOptions = { ...options };  // runTask() consumes candidate_labels
      const output = oneAtATime
        ? [await this.run(items[0], taskOptions)]
        : await this.run(items, taskOptions);
      if (!Array.isArray(output) || output.length !== items.length) {
        throw new Error(`${this.rt.task} returned ${Array.isArray(output) ? output.length : 'no list of'} results for ${items.length} inputs`);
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
      this.batchRun = null;
      run.finish();
    }
  }

  async call(...args) {
    let output;
    try {
      output = await this.rt.taskPipeline(...args);
    } catch (error) {
      if (this.rt.backend === 'webgpu' && isWebGPUFailure(error)) {
        refreshTransformers();
        if (this.rt.backendFallback) {
          return await this._retryOnWasm(String(error?.message ?? error), args);
        }
      }
      throw new Error(`${this.rt.task} failed: ${String(error?.message ?? error)}`, { cause: error });
    }
    // Some adapters run without an error and return nothing (Adreno 6xx). A truly empty photo or silence costs one
    // more run on WASM, and WASM's answer is the one returned.
    if (this.rt.backend === 'webgpu' && this.rt.backendFallback && isEmptyResult(output)) {
      return await this._retryOnWasm('WebGPU returned an empty result', args);
    }
    return output;
  }

  // A WebGPU run that raised or returned nothing: free the pipeline, load the same model on WASM (from the fresh
  // Transformers.js the caller asked for after an error), run once more. Later runs of this runtime stay on WASM.
  async _retryOnWasm(reason, args) {
    console.warn(`WebGPU failed running ${this.rt.task}, using WASM: ${reason}`);
    try {
      await this.rt._release('taskPipeline');
    } catch {
      // The failed pipeline is gone either way; a release error must not hide the retry.
    }
    try {
      const { pipeline, RawImage } = await loadTransformers();
      args = args.map((arg) => adoptImages(arg, RawImage));
      const modelId = resolveModelId(this.rt.taskModel).replace(/@main$/, '');
      this.rt.taskPipeline = await this.rt._loadPipelineWithDtypeFallback(pipeline, this.rt.task, modelId, {
        device: 'wasm',
        ...(this.rt.hostedModels.includes(modelId) ? { local_files_only: true } : {}),
      });
      if (this.rt.imageSize !== null) {
        setImageSize(this.rt.taskPipeline, this.rt.imageSize, this.rt.task);
      }
      this.rt._useBackend('wasm', reason);
      return await this.rt.taskPipeline(...args);
    } catch (retryError) {
      throw new Error(`${this.rt.task} failed: ${String(retryError?.message ?? retryError)} (WebGPU had failed first: ${reason})`,
        { cause: retryError });
    }
  }
}

export { Task };
