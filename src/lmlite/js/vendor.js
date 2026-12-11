import { siteRoot } from './ids.js';

// Pinned: scripts/lite-build.sh self-hosts this exact version (and its onnxruntime-web files) in each site.
const TRANSFORMERS_VERSION = '4.3.2';

const TRANSFORMERS_URL = `https://cdn.jsdelivr.net/npm/@huggingface/transformers@${TRANSFORMERS_VERSION}`;

let transformersModule = null;

// A WebGPU run that failed leaves onnxruntime-web in a state where a session created afterwards, even a WASM one, fails
// with the same error. After such a failure the next load imports a fresh copy of Transformers.js, whose onnxruntime-web starts clean.
// It works for the vendored bundle and for jsDelivr alike: the default jsDelivr file is the same self-contained bundle,
// with onnxruntime-web's JavaScript inside (tests/browser/test_backend_fallback.py runs both paths).
let transformersGeneration = 0;

const withQuery = (url, ...params) => {
  const query = params.filter(Boolean).join('&');
  return query ? `${url}?${query}` : url;
};

// The files a site serves itself change with a build, and GitHub Pages lets a browser keep them for a while: an iPad kept
// an old onnxruntime-web for an hour after a fix (#45). The build writes a hash of the files to version.txt. It is asked
// for with `no-cache`, a revalidation that costs a small request, and goes into the URL of every file, so a changed
// file is fetched at once and an unchanged one stays cached. An older site has none: the plain URLs.
const vendorVersions = new Map();

function vendorVersion(base) {
  if (!vendorVersions.has(base)) {
    vendorVersions.set(base, (async () => {
      try {
        const response = await fetch(`${base}version.txt`, { cache: 'no-cache' });
        return response.ok ? (await response.text()).trim() : '';
      } catch {
        return '';
      }
    })());
  }
  return vendorVersions.get(base);
}

// A site whose build wrote version.txt meant to be self-contained: a vendored file that does not load then falls back to
// jsDelivr silently, so say so. A site without version.txt never had the files, and the CDN is its normal path.
function warnVendorMissing(version, file) {
  if (version) {
    console.warn(`lmLite: vendor/transformers/${file} did not load although the site has a build (version.txt): using jsDelivr instead, so the site is not self-contained.`);
  }
}

// Transformers.js from the site's vendor/transformers/ when the build put it there, else from jsDelivr.
function loadTransformers() {
  transformersModule ??= (async () => {
    const fresh = transformersGeneration ? `fresh=${transformersGeneration}` : '';
    const root = siteRoot();
    if (root) {
      const base = `${root}vendor/transformers/`;
      const version = await vendorVersion(base);
      const rev = version && `rev=${version}`;
      let transformers = null;
      try {
        transformers = await import(withQuery(`${base}transformers.min.js`, rev, fresh));
      } catch {
        warnVendorMissing(version, 'transformers.min.js');  // else not self-hosted: the CDN below
      }
      if (transformers) {
        // Transformers.js points onnxruntime-web at jsDelivr, picking the file variant for the browser; keep the
        // variant, serve it from the site.
        const wasm = transformers.env.backends.onnx.wasm;
        if (wasm.wasmPaths && typeof wasm.wasmPaths === 'object') {
          wasm.wasmPaths = Object.fromEntries(
            Object.entries(wasm.wasmPaths).map(([kind, url]) => [kind, withQuery(base + url.split('/').pop(), rev)])
          );
        }
        return transformers;
      }
    }
    return import(withQuery(TRANSFORMERS_URL, fresh));
  })().catch((error) => {
    transformersModule = null;  // let the next call retry, e.g. after a network error
    throw error;
  });
  return transformersModule;
}

// After a WebGPU failure the next load imports a fresh copy: the old one may keep a rejected session.
function refreshTransformers() {
  transformersModule = null;
  transformersGeneration += 1;
}

export { TRANSFORMERS_VERSION, withQuery, vendorVersion, warnVendorMissing, loadTransformers, refreshTransformers };
