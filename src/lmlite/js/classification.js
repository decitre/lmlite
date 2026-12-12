import { isEmptyResult, isWebGPUFailure, loadWithBackendFallback } from './backend.js';
import { resolveModelId } from './ids.js';
import { loadTransformers, refreshTransformers } from './vendor.js';

// The text-classification model of a runtime: its pipeline and its WebGPU-to-WASM retry. It loads on the backend
// of the runtime (`rt`), which also supplies backend fallback and hosted models.
class Classification {
  constructor(rt, config) {
    this.rt = rt;
    this.model = config.classification_model ?? null;
    this.pipeline = null;
  }

  async load({ pipeline, env, report, onProgress, sourceOptions }) {
    try {
      const classificationModelId = resolveModelId(this.model).replace(/@main$/, '');
      report(classificationModelId, 'loading');
      console.log(`Loading classification model: ${classificationModelId}`);
      const { value, backend, reason } = await loadWithBackendFallback({
        device: this.rt.backend,
        enabled: this.rt.backendFallback,
        what: classificationModelId,
        load: (device) => this.rt._loadPipelineWithDtypeFallback(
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
      this.pipeline = value;
      this.rt._useBackend(backend, reason);
      console.log(`Classification model loaded successfully: ${this.model}`);
    } catch (error) {
      throw new Error(
        `Failed to load classification model '${this.model}': ${error.message}`
      );
    }
  }

  async run(text, top_k = null) {
    if (!this.pipeline) {
      throw new Error("No classification model configured");
    }

    const call = () => (top_k === null || top_k === undefined) ? this.pipeline(text) : this.pipeline(text, { top_k });
    let output;
    try {
      output = await call();
    } catch (error) {
      if (this.rt.backend !== 'webgpu' || !isWebGPUFailure(error)) {
        throw error;
      }
      refreshTransformers();
      if (!this.rt.backendFallback) {
        throw error;
      }
      return await this._retryOnWasm(String(error?.message ?? error), call);
    }
    if (this.rt.backend === 'webgpu' && this.rt.backendFallback && isEmptyResult(output)) {
      return await this._retryOnWasm('WebGPU returned an empty result', call);
    }
    return output;
  }

  // The same for a classifier, which loads on the runtime's backend.
  async _retryOnWasm(reason, call) {
    console.warn(`WebGPU failed classifying, using WASM: ${reason}`);
    try {
      await this.rt._release('classifier');
    } catch {
      // The failed classifier is gone either way; a release error must not hide the retry.
    }
    try {
      const { pipeline } = await loadTransformers();
      const modelId = resolveModelId(this.model).replace(/@main$/, '');
      this.pipeline = await this.rt._loadPipelineWithDtypeFallback(pipeline, 'text-classification', modelId, {
        device: 'wasm',
        ...(this.rt.hostedModels.includes(modelId) ? { local_files_only: true } : {}),
      });
      this.rt._useBackend('wasm', reason);
      return await call();
    } catch (retryError) {
      retryError.message = `${retryError.message} (WebGPU had failed first: ${reason})`;
      throw retryError;
    }
  }
}

export { Classification };
