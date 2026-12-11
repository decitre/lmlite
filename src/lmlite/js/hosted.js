import { resolveModelId, siteRoot } from './ids.js';

// Hosted model id -> base URL of its hosted files.
const hostedModelBases = new Map();

// Transformers.js 4.3 checks whether tokenizer_config.json exists on the Hub even for local_files_only models
// (get_tokenizer_files ignores the option, and skips the local check for an HTTP localModelPath). Serve Hub
// requests for hosted models from the hosted files, so a site works where huggingface.co is blocked.
function routeHostedModels(env) {
  if (env.fetch.lmliteHosted) {
    return;
  }
  const fetchFn = env.fetch;
  const routed = (input, init) => {
    const match = typeof input === 'string' && input.match(/^https:\/\/huggingface\.co\/([^/]+\/[^/]+)\/resolve\/main\/(.+)$/);
    const base = match && hostedModelBases.get(match[1]);
    return fetchFn(base ? `${base}${match[1]}/${match[2]}` : input, init);
  };
  routed.lmliteHosted = true;
  env.fetch = routed;
}

const MANIFEST_ATTEMPTS = 3;

const MANIFEST_RETRY_MS = 250;

async function getHostedModelBase(modelName, configuredBase = null) {
  const [modelId, revision] = resolveModelId(modelName).split('@', 2);
  // Hosted trees represent one snapshot, not arbitrary Hub revisions.
  if (revision && revision !== 'main') {
    return null;
  }
  let base = configuredBase;
  if (!base) {
    const root = siteRoot();
    if (!root) {
      return null;
    }
    base = `${root}files/models/`;
  }
  const url = new URL(base.endsWith('/') ? base : `${base}/`, globalThis.location?.href);
  if (!['http:', 'https:'].includes(url.protocol)) {
    throw new Error('hosted_models_url must be an HTTP(S) URL');
  }
  const manifestUrl = new URL('manifest.json', url);
  let response;
  let failure = null;  // what the last attempt hit, if it did not give a usable answer
  // GitHub Pages and other hosts answer 5xx now and then, and a worker's fetch can fail: try a few times.
  for (let attempt = 1; attempt <= MANIFEST_ATTEMPTS; attempt++) {
    try {
      response = await fetch(manifestUrl, { signal: AbortSignal.timeout(15000) });
      failure = response.status >= 500 ? new Error(`Hosted model manifest request failed: ${response.status} ${response.url}`) : null;
    } catch (error) {
      response = null;
      failure = error;
    }
    if (!failure) {
      break;
    }
    if (attempt < MANIFEST_ATTEMPTS) {
      await new Promise((resolve) => setTimeout(resolve, MANIFEST_RETRY_MS * attempt));
    }
  }
  if (!configuredBase) {
    // The site's own manifest is optional: its absence, or a host that will not serve it, means "nothing hosted",
    // and the model loads from the Hub. Only an explicit hosted_models_url is held to a working manifest.
    if (failure) {
      console.warn(`Could not read the site's hosted model manifest (${failure.message ?? failure}); loading from the Hub.`);
      return null;
    }
    if (!response.ok) {
      return null;  // 404 when the site hosts no models; anything else is not a manifest either
    }
  }
  if (failure) {
    throw failure;
  }
  if (!response.ok) {
    throw new Error(`Hosted model manifest request failed: ${response.status} ${response.url}`);
  }
  const manifest = await response.json();
  if (!Array.isArray(manifest.models) || manifest.models.some(id =>
    typeof id !== 'string' || !/^[\w.-]+\/[\w.-]+$/.test(id) ||
    id.split('/').some(part => part === '.' || part === '..')
  )) {
    throw new Error('Invalid hosted model manifest: expected a models array of namespace/model IDs');
  }
  return manifest.models.includes(modelId) ? url.href : null;
}

function modelFilePathFromUrl(requestUrl, modelId) {
  const pathname = new URL(requestUrl).pathname;
  const modelPrefix = `/${modelId}/resolve/`;
  const modelPathStart = pathname.indexOf(modelPrefix);
  if (modelPathStart >= 0) {
    const revisionAndPath = pathname.slice(modelPathStart + modelPrefix.length);
    const pathStart = revisionAndPath.indexOf('/');
    if (pathStart >= 0) {
      return revisionAndPath.slice(pathStart + 1);
    }
  }
  const hostedPrefix = `/${modelId}/`;
  const hostedPathStart = pathname.indexOf(hostedPrefix);
  if (hostedPathStart >= 0) {
    return pathname.slice(hostedPathStart + hostedPrefix.length);
  }
  return pathname.split('/').pop();
}

export { hostedModelBases, routeHostedModels, getHostedModelBase, modelFilePathFromUrl };
