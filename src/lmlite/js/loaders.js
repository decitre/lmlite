import { PACKING_OFF, limitedHeap, loadWithBackendFallback } from './backend.js';
import { loadFailure } from './errors.js';
import { resolveModelId } from './ids.js';
import { setImageSize } from './images.js';
import { taskDtypes } from './tasks.js';
import { yieldBeforeEachStep } from './tokens.js';

// Each loads one model of the runtime config into its field, on the backend that works.
async function initGenerator(rt, { pipeline, env, report, onProgress, sourceOptions }) {
  let stage = 'load';
  try {
    const generatorModelId = resolveModelId(rt.generatorModel).replace(/@main$/, '');
    report(generatorModelId, 'loading');
    console.log(`Loading text-generation model: ${generatorModelId}`);
    const { backend, reason } = await loadWithBackendFallback({
      device: rt.backend,
      enabled: rt.backendFallback,
      what: generatorModelId,
      load: async (device) => {
        stage = 'load';
        rt.generator = await rt._loadPipelineWithDtypeFallback(
          pipeline,
          "text-generation",
          generatorModelId,
          {
            device,
            ...sourceOptions(generatorModelId),
            progress_callback: onProgress(generatorModelId)
          }
        );
        yieldBeforeEachStep(rt.generator.model);
        console.log(`Model loaded successfully: ${rt.generatorModel}`);
        console.log(`Warming up model...`);
        report(generatorModelId, 'warming up');
        stage = 'warm up';
        await rt.generator("test", { max_new_tokens: 1 });
        console.log(`Model warm-up complete`);
      },
      cleanup: () => rt._release('generator'),  // the WebGPU buffers go before the second load
    });
    rt._useBackend(backend, reason);
  } catch (error) {
    throw loadFailure({ stage, what: 'text-generation', model: rt.generatorModel, backend: rt.backend, error, env });
  }
}

async function initEmbedder(rt, { pipeline, env, report, onProgress, sourceOptions }) {
  try {
    const embeddingModelId = resolveModelId(rt.embeddingModel).replace(/@main$/, '');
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
    if (rt.embeddingDtype) {
      console.log(`Pinning embedding dtype: ${rt.embeddingDtype}`);
    }
    const { value, backend, reason } = await loadWithBackendFallback({
      device: rt.embeddingBackend,
      enabled: rt.backendFallback,
      what: embeddingModelId,
      load: (device) => pipeline("feature-extraction", embeddingModelId, {
        ...embeddingOptions,
        ...(device === null ? {} : { device }),
        ...(rt.embeddingDtype ? { dtype: rt.embeddingDtype } : {}),
        ...(limitedHeap() ? { session_options: PACKING_OFF } : {}),
      }),
    });
    rt.embedder = value;
    if (reason) {
      rt.embeddingBackend = backend;
      rt.fallbackReason = reason;
    }
    console.log(`Embedding model loaded successfully: ${rt.embeddingModel}`);
  } catch (error) {
    throw new Error(
      `Failed to load embedding model '${rt.embeddingModel}': ${error.message}`
    );
  }
}

async function initClassifier(rt, { pipeline, env, report, onProgress, sourceOptions }) {
  try {
    const classificationModelId = resolveModelId(rt.classificationModel).replace(/@main$/, '');
    report(classificationModelId, 'loading');
    console.log(`Loading classification model: ${classificationModelId}`);
    const { value, backend, reason } = await loadWithBackendFallback({
      device: rt.backend,
      enabled: rt.backendFallback,
      what: classificationModelId,
      load: (device) => rt._loadPipelineWithDtypeFallback(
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
    rt.classifier = value;
    rt._useBackend(backend, reason);
    console.log(`Classification model loaded successfully: ${rt.classificationModel}`);
  } catch (error) {
    throw new Error(
      `Failed to load classification model '${rt.classificationModel}': ${error.message}`
    );
  }
}

async function initTask(rt, { pipeline, env, report, onProgress, sourceOptions }) {
  try {
    const taskModelId = resolveModelId(rt.taskModel).replace(/@main$/, '');
    report(taskModelId, 'loading');
    console.log(`Loading ${rt.task} model: ${taskModelId}`);
    const { value, backend, reason } = await loadWithBackendFallback({
      device: rt.backend,
      enabled: rt.backendFallback,
      what: taskModelId,
      load: (device) => rt._loadPipelineWithDtypeFallback(
        pipeline,
        rt.task,
        taskModelId,
        {
          device,
          ...sourceOptions(taskModelId),
          progress_callback: onProgress(taskModelId)
        },
        taskDtypes(device)
      ),
    });
    rt.taskPipeline = value;
    if (rt.imageSize !== null) {
      setImageSize(rt.taskPipeline, rt.imageSize, rt.task);
    }
    rt._useBackend(backend, reason);
    console.log(`${rt.task} model loaded successfully: ${rt.taskModel}`);
  } catch (error) {
    throw loadFailure({ stage: 'load', what: rt.task, model: rt.taskModel, backend: rt.backend, error, env });
  }
}

export { initClassifier, initEmbedder, initGenerator, initTask };
