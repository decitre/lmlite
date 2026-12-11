import { PACKING_OFF, isWebGPUFailure, limitedHeap, loadWithBackendFallback } from './backend.js';
import { clearModelCache } from './cache.js';
import { siteRoot } from './ids.js';
import { loadTransformers, vendorVersion, warnVendorMissing, withQuery } from './vendor.js';

// Transformers.js does not export onnxruntime-web, so load the build it uses: the frontend from the site's
// vendor/transformers/ when a build put it there, else from jsDelivr. The wasm files are Transformers.js's own.
let ortModule = null;

function loadOrt() {
  ortModule ??= (async () => {
    const { env } = await loadTransformers();
    const onnx = env.backends.onnx;
    const file = 'ort.webgpu.min.mjs';  // includes the WASM execution provider
    const root = siteRoot();
    let ort = null;
    if (root) {
      const base = `${root}vendor/transformers/`;
      const version = await vendorVersion(base);
      try {
        ort = await import(withQuery(base + file, version && `rev=${version}`));
      } catch {
        warnVendorMissing(version, file);  // else not self-hosted: the CDN below
      }
    }
    ort ??= await import(`https://cdn.jsdelivr.net/npm/onnxruntime-web@${onnx.versions.web}/dist/${file}`);
    ort.env.wasm.wasmPaths = onnx.wasm.wasmPaths;
    return ort;
  })().catch((error) => {
    ortModule = null;
    throw error;
  });
  return ortModule;
}

const TENSOR_ARRAYS = {
  float32: Float32Array, float64: Float64Array, int8: Int8Array, uint8: Uint8Array, int16: Int16Array,
  uint16: Uint16Array, int32: Int32Array, uint32: Uint32Array, int64: BigInt64Array, uint64: BigUint64Array,
  bool: Uint8Array,
  // Float16Array where the browser has it; onnxruntime-web also takes the raw half-float bits.
  float16: globalThis.Float16Array ?? Uint16Array,
};

class OnnxModel {
  // `reloadOnWasm`, when given, makes a WASM session of the same model for a WebGPU run that fails.
  constructor(session, info, reloadOnWasm = null) {
    this.session = session;
    this.info = info;
    this.reloadOnWasm = reloadOnWasm;
  }

  // JSON, so the description crosses both Python bridges.
  describe() {
    return JSON.stringify(this.info);
  }

  // `meta` is JSON [{name, dtype, dims}]; `buffers` holds one Uint8Array of raw little-endian values per input.
  // Returns [JSON [{name, dtype, dims}], ...one Uint8Array per output].
  async run(meta, buffers) {
    const ort = await loadOrt();
    const feeds = {};
    JSON.parse(meta).forEach(({ name, dtype, dims }, i) => {
      const Array_ = TENSOR_ARRAYS[dtype];
      if (!Array_) {
        throw new TypeError(`Unsupported dtype '${dtype}' for input '${name}'.`);
      }
      const copy = new Uint8Array(buffers[i]);  // a fresh, aligned buffer
      feeds[name] = new ort.Tensor(dtype, new Array_(copy.buffer), dims);
    });
    try {
      return await this._execute(feeds);
    } catch (error) {
      // shortcut: only a raised WebGPU error is retried, not an empty output (a zero-size output can be right for a bare
      // model); onnxruntime-web stays shared with the failed session, so the retry may fail there. Revisit if seen.
      if (!this.reloadOnWasm || this.info.backend !== 'webgpu' || !isWebGPUFailure(error)) {
        throw error;
      }
      const reason = String(error?.message ?? error);
      console.warn(`WebGPU failed running the ONNX model, using WASM: ${reason}`);
      try {
        await this.session.release();
      } catch {
        // The failed session is gone either way; a release error must not hide the retry.
      }
      try {
        this.session = await this.reloadOnWasm();
        this.reloadOnWasm = null;
        Object.assign(this.info, { backend: 'wasm', execution_provider: 'wasm', backend_fallback_reason: reason });
        return await this._execute(feeds);
      } catch (retryError) {
        retryError.message = `${retryError.message} (WebGPU had failed first: ${reason})`;
        throw retryError;
      }
    }
  }

  async _execute(feeds) {
    const results = await this.session.run(feeds);
    const described = [];
    const outputs = [];
    for (const name of this.session.outputNames) {
      const tensor = results[name];
      const data = await tensor.getData();  // also reads back GPU outputs
      described.push({ name, dtype: tensor.type, dims: [...tensor.dims] });
      outputs.push(new Uint8Array(data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength)));
      tensor.dispose?.();
    }
    return [JSON.stringify(described), ...outputs];
  }

  async dispose() {
    await this.session?.release();
    this.session = null;
  }
}

function describeValues(metadata, names) {
  const byName = new Map((metadata ?? []).map((value) => [value.name, value]));
  return names.map((name) => {
    const { type = null, shape = null } = byName.get(name) ?? {};
    return { name, dtype: type, shape };  // symbolic dimensions stay strings
  });
}

const ONNX_CACHE = 'lmlite-onnx-models';  // contains 'onnx', so clearModelCache() deletes it

async function sha256Hex(bytes) {
  if (!globalThis.crypto?.subtle) {
    return null;  // not a secure context
  }
  return [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))]
    .map((byte) => byte.toString(16).padStart(2, '0')).join('');
}

// Bytes of a model URL, from the Cache API when they are there and match `sha256`. Returns {bytes, sha256, cache},
// where `cache` is 'cached' (served from the cache), 'downloaded' (stored) or null (not stored).
async function fetchOnnxBytes(url, expected, useCache) {
  const cache = useCache && typeof caches !== 'undefined' ? await caches.open(ONNX_CACHE) : null;
  const hit = await cache?.match(url);
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    const hash = hit.headers.get('x-lmlite-sha256') || await sha256Hex(bytes);
    if (!expected || hash === expected) {
      return { bytes, sha256: hash, cache: 'cached' };
    }
    await cache.delete(url);  // the file at this URL changed
  }
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText} for ${url}`);
  }
  const bytes = new Uint8Array(await response.arrayBuffer());
  const hash = await sha256Hex(bytes);
  if (expected && hash !== expected) {
    throw new Error(`SHA-256 mismatch for ${url}: expected ${expected}, got ${hash}`);
  }
  let stored = null;
  try {
    await cache?.put(url, new Response(bytes, { headers: { 'x-lmlite-sha256': hash ?? '' } }));
    stored = cache ? 'downloaded' : null;
  } catch {
    // Quota exceeded or storage blocked: the model still loads, it is just not kept.
  }
  return { bytes, sha256: hash, cache: stored };
}

// `source` is a URL or the model's bytes. With `sha256`, the bytes must match it. URLs are kept in the Cache API
// unless `useCache` is false. Throws if the backend cannot create the session. With `backendFallback`, 'webgpu' falls
// back to 'wasm' when there is no adapter or the session cannot be created for a WebGPU-specific reason (an operator or
// float16 the adapter lacks); `backend` and `backend_fallback_reason` in the description say what happened.
async function loadOnnxModel(source, backend = 'wasm', expectedSha256 = null, useCache = true, backendFallback = true) {
  const ort = await loadOrt();
  let loaded;
  let kept = null;  // given bytes, kept only so that a WebGPU session can be rebuilt on WASM
  if (typeof source === 'string') {
    loaded = await fetchOnnxBytes(source, expectedSha256, useCache);
  } else {
    const bytes = kept = new Uint8Array(source);
    loaded = { bytes, sha256: await sha256Hex(bytes), cache: null };
    if (expectedSha256 && loaded.sha256 !== expectedSha256) {
      throw new Error(`SHA-256 mismatch: expected ${expectedSha256}, got ${loaded.sha256}`);
    }
  }
  const { value: session, backend: used, reason } = await loadWithBackendFallback({
    device: backend,
    enabled: backendFallback,
    what: 'the ONNX model',
    load: (device) => ort.InferenceSession.create(loaded.bytes, { executionProviders: [device], ...(limitedHeap() ? PACKING_OFF : {}) }),
  });
  const sessionOptions = { executionProviders: ['wasm'], ...(limitedHeap() ? PACKING_OFF : {}) };
  // A URL is read again, from the Cache API when it was stored; given bytes are the ones kept above.
  const reloadOnWasm = used === 'webgpu' && backendFallback
    ? async () => ort.InferenceSession.create(kept ?? (await fetchOnnxBytes(source, expectedSha256, useCache)).bytes, sessionOptions)
    : null;
  return new OnnxModel(session, {
    backend: used,
    execution_provider: used,  // one provider is requested, so creation succeeding means it is the one used
    backend_fallback_reason: reason,
    sha256: loaded.sha256,
    size: loaded.bytes.byteLength,
    cache_status: loaded.cache,
    inputs: describeValues(session.inputMetadata, session.inputNames),
    outputs: describeValues(session.outputMetadata, session.outputNames),
  }, reloadOnWasm);
}

// --- Cache injection ---

export { loadOnnxModel };
