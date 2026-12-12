import { PACKING_OFF, isWebGPUFailure, limitedHeap, loadWithBackendFallback } from './backend.js';
import { resolveModelId } from './ids.js';
import { refreshTransformers, loadTransformers } from './vendor.js';

// The embedding model of a runtime: its settings, its pipeline and its WebGPU-to-WASM retry. `rt` supplies what
// the models share (backend fallback, hosted models, the reason a fallback happened).
class Embedding {
  constructor(rt, config) {
    this.rt = rt;
    this.model = config.embedding_model;
    this.backend = config.embedding_backend == null ? null : config.embedding_backend.toLowerCase();
    // Pin the dtype to make embeddings reproducible: a consumer that precomputes anchor vectors offline must load the
    // SAME quantization the browser runs, or the cosines (and any margin/threshold tuned on them) drift. When null,
    // Transformers.js's default dtype is kept.
    this.dtype = config.embedding_dtype ?? null;
    this.pipeline = null;
  }

  async load({ pipeline, env, report, onProgress, sourceOptions }) {
    try {
      const embeddingModelId = resolveModelId(this.model).replace(/@main$/, '');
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
      if (this.dtype) {
        console.log(`Pinning embedding dtype: ${this.dtype}`);
      }
      const { value, backend, reason } = await loadWithBackendFallback({
        device: this.backend,
        enabled: this.rt.backendFallback,
        what: embeddingModelId,
        load: (device) => pipeline("feature-extraction", embeddingModelId, {
          ...embeddingOptions,
          ...(device === null ? {} : { device }),
          ...(this.dtype ? { dtype: this.dtype } : {}),
          ...(limitedHeap() ? { session_options: PACKING_OFF } : {}),
        }),
      });
      this.pipeline = value;
      if (reason) {
        this.backend = backend;
        this.rt.fallbackReason = reason;
      }
      console.log(`Embedding model loaded successfully: ${this.model}`);
    } catch (error) {
      throw new Error(
        `Failed to load embedding model '${this.model}': ${error.message}`
      );
    }
  }

  async run(text) {
    if (!this.pipeline) {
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
    const call = () => this.pipeline(text, { pooling: "mean", normalize: true });
    let result;
    try {
      result = await call();
    } catch (error) {
      if (this.backend !== 'webgpu' || !isWebGPUFailure(error)) {
        throw error;
      }
      refreshTransformers();
      if (!this.rt.backendFallback) {
        throw error;
      }
      result = await this._retryOnWasm(String(error?.message ?? error), call);
    }
    if (this.backend === 'webgpu' && this.rt.backendFallback && result.data.length === 0) {
      result = await this._retryOnWasm('WebGPU returned an empty embedding', call);
    }
    return Array.from(result.data);
  }

  // A WebGPU embedding that raised or came back empty: free the embedder, load the model on WASM, run once more.
  async _retryOnWasm(reason, call) {
    const rt = this.rt;
    console.warn(`WebGPU failed embedding, using WASM: ${reason}`);
    try {
      await rt._release('embedder');
    } catch {
      // The failed embedder is gone either way; a release error must not hide the retry.
    }
    try {
      const { pipeline } = await loadTransformers();
      const modelId = resolveModelId(this.model).replace(/@main$/, '');
      this.pipeline = await pipeline('feature-extraction', modelId, {
        device: 'wasm',
        ...(rt.hostedModels.includes(modelId) ? { local_files_only: true } : {}),
        ...(this.dtype ? { dtype: this.dtype } : {}),
        ...(limitedHeap() ? { session_options: PACKING_OFF } : {}),
      });
      this.backend = 'wasm';
      rt.fallbackReason = reason;
      return await call();
    } catch (retryError) {
      retryError.message = `${retryError.message} (WebGPU had failed first: ${reason})`;
      throw retryError;
    }
  }
}

export { Embedding };
