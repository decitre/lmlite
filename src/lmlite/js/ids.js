const DEFAULT_MODEL_NAMESPACE = 'Xenova';

function resolveModelId(modelName) {
  if (!modelName || typeof modelName !== 'string') {
    return modelName;
  }
  return modelName.includes('/') ? modelName : `${DEFAULT_MODEL_NAMESPACE}/${modelName}`;
}

function modelIdCandidates(modelName) {
  return [...new Set([resolveModelId(modelName), modelName].filter(Boolean))];
}

// The JupyterLite site root URL (ending in '/'), or null when the page or worker URL does not identify it.
function siteRoot() {
  const location = globalThis.location;
  if (!location || !['http:', 'https:'].includes(location.protocol)) {
    return null;
  }
  const marker = location.pathname.match(/\/(?:extensions|lab|retro|tree)\//);
  return marker ? `${location.origin}${location.pathname.slice(0, marker.index)}/` : null;
}

export { resolveModelId, modelIdCandidates, siteRoot };
