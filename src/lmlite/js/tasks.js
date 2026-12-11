// Transformers.js tasks exposed through the generic pipeline interface.
// Generation, embeddings and text classification keep their dedicated methods.
// Tasks that return images (the others return labels, boxes and vectors); their inputs are images too.
const IMAGE_OUTPUT_TASKS = ['background-removal', 'depth-estimation', 'image-segmentation', 'image-to-image'];

const IMAGE_TASKS = [
  'image-classification', 'zero-shot-image-classification', 'image-feature-extraction', 'object-detection',
  ...IMAGE_OUTPUT_TASKS,
];

const SPEECH_TASKS = ['text-to-speech', 'text-to-audio'];  // Transformers.js treats them as one task

// Tasks whose input is audio: a WAV URL, or mono samples at 16 kHz.
const AUDIO_INPUT_TASKS = ['automatic-speech-recognition', 'audio-classification'];

const SUPPORTED_TASKS = ['zero-shot-classification', ...AUDIO_INPUT_TASKS, 'translation', ...IMAGE_TASKS, ...SPEECH_TASKS];

function unsupportedTaskError(task) {
  return new Error(
    `Unsupported task '${task}'. Supported pipeline tasks are: ${SUPPORTED_TASKS.join(', ')}. ` +
    `Use generate()/chat(), embed() or classify() for text generation, embeddings and text classification.`
  );
}

// Dtype order tried when no dtype is configured (generation, classification and task pipelines).
const DEFAULT_DTYPES = ['q8', 'int8', 'fp32'];

// Task pipelines on WebGPU: q8 is no faster than WASM there (often slower), fp32 is 2 to 20 times faster (#192).
const TASK_WEBGPU_DTYPES = ['fp32', 'q8', 'int8'];

// Tasks that do not use the task pipeline loader (generation, classification, embeddings).
const NON_TASK_PIPELINES = ['text-generation', 'text-classification', 'feature-extraction'];

const taskDtypes = (device) => (device === 'webgpu' ? TASK_WEBGPU_DTYPES : DEFAULT_DTYPES);

export { IMAGE_OUTPUT_TASKS, IMAGE_TASKS, SPEECH_TASKS, AUDIO_INPUT_TASKS, SUPPORTED_TASKS, unsupportedTaskError, DEFAULT_DTYPES, NON_TASK_PIPELINES, taskDtypes };
