// Mocks that the test files of the runtime modules share: the Transformers.js and onnxruntime-web the runtime imports
// from jsDelivr. Each test file registers them: vi.mock(url, () => transformersMock()).
import { vi } from 'vitest';

function transformersMock() {
  class PreTrainedTokenizer {
    constructor(json, config) { this.json = json; this.config = config; }
    get_vocab() { return new Map(this.json.model.vocab.map((token, id) => [token, id])); }
    encode(text, { add_special_tokens = true } = {}) { return [...text].map(c => c.charCodeAt(0)).concat(add_special_tokens ? [0] : []); }
    decode(ids) { return String.fromCharCode(...ids); }
  }
  class BertTokenizer extends PreTrainedTokenizer {}
  return {
  PreTrainedTokenizer,
  BertTokenizer,
  pipeline: vi.fn(),
  RawImage: class {
    constructor(data, width, height, channels) { Object.assign(this, { data, width, height, channels }); }
    static fromBlob = vi.fn(async (blob) => ({ blob }));
    static read = vi.fn(async (url) => ({ url }));
  },
  env: {
    fetch: vi.fn(async () => new Response('{}')),
    backends: { onnx: { versions: { web: '1.2.3' }, wasm: { wasmPaths: { mjs: 'a.mjs', wasm: 'a.wasm' } } } },
  },
  InterruptableStoppingCriteria: class {
    interrupted = false;
    interrupt() { this.interrupted = true; }
  },
  // Emits each streamed token as one chunk, like TextStreamer's callback_function.
  TextStreamer: class {
    constructor(tokenizer, options) { this.options = options; }
    put(text) { this.options.callback_function(text); }
  },
  ModelRegistry: {
    get_available_dtypes: vi.fn(),
    is_pipeline_cached_files: vi.fn(),
    get_file_metadata: vi.fn(),
  },
  };
}

function ortMock() {
  class Tensor {
    constructor(type, data, dims) { Object.assign(this, { type, data, dims }); }
    async getData() { return this.data; }
  }
  const session = {
    inputNames: ['x'], outputNames: ['y'],
    inputMetadata: [{ name: 'x', type: 'float32', shape: ['batch', 3] }],
    outputMetadata: [{ name: 'y', type: 'float32', shape: ['batch', 3] }],
    run: vi.fn(async ({ x }) => ({ y: new Tensor('float32', x.data.map(v => v * 2), x.dims) })),
    release: vi.fn(async () => {}),
  };
  return { env: { wasm: {} }, Tensor, InferenceSession: { create: vi.fn(async () => session) }, session };
}

export { transformersMock, ortMock };
