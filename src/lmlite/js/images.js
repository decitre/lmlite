import { loadTransformers } from './vendor.js';

// Encoded bytes (ArrayBuffer/Uint8Array), a URL string, or ["raw", pixels, width, height, channels] -> RawImage.
async function toRawImage(value) {
  const { RawImage } = await loadTransformers();
  if (typeof value === 'string') {
    return await RawImage.read(value);
  }
  if (Array.isArray(value) && value[0] === 'raw') {
    const [, pixels, width, height, channels] = value;
    return new RawImage(new Uint8ClampedArray(pixels), width, height, channels);
  }
  try {
    return await RawImage.fromBlob(new Blob([value]));
  } catch (error) {
    throw new Error(`The image could not be decoded: ${String(error?.message ?? error)}`, { cause: error });
  }
}

// A RawImage made by another copy of Transformers.js (the one before a WebGPU failure) is rebuilt with `RawImage`, the
// class of the copy in use: a pipeline checks `instanceof` and refuses the old one as "Unsupported input type".
function adoptImages(value, RawImage) {
  if (Array.isArray(value)) {
    return value.map((item) => adoptImages(item, RawImage));
  }
  const isImage = value && typeof value === 'object' && value.width && value.height && value.channels && value.data;
  return isImage && !(value instanceof RawImage)
    ? new RawImage(value.data, value.width, value.height, value.channels)
    : value;
}

// The result of an image-output task as [JSON structure, ...one Uint8Array per image or tensor]: every RawImage in
// `value` becomes {$buffer: i, width, height, channels} and every Tensor {$buffer: i, dtype, shape}, so each image
// crosses the bridge as one buffer. Images are PNG files, or raw pixels with `raw`. A worker has no <canvas>: the
// PNG comes from RawImage.toBlob(), which uses OffscreenCanvas there.
async function packImages(value, raw) {
  const buffers = [];
  const isImage = (item) => item && typeof item === 'object' && item.width && item.height && item.channels && item.data;
  const isTensor = (item) => item && typeof item === 'object' && item.dims && item.ort_tensor;
  const walk = async (item) => {
    if (isImage(item)) {
      const bytes = raw
        ? new Uint8Array(item.data.buffer.slice(item.data.byteOffset, item.data.byteOffset + item.data.byteLength))
        : new Uint8Array(await (await item.toBlob('image/png')).arrayBuffer());
      buffers.push(bytes);
      return { $buffer: buffers.length - 1, width: item.width, height: item.height, channels: item.channels };
    }
    if (isTensor(item)) {
      const data = Float32Array.from(item.data);
      buffers.push(new Uint8Array(data.buffer));
      return { $buffer: buffers.length - 1, dtype: 'float32', shape: [...item.dims] };
    }
    if (Array.isArray(item)) {
      return await Promise.all(item.map(walk));
    }
    if (item && typeof item === 'object') {
      return Object.fromEntries(await Promise.all(Object.entries(item).map(async ([key, entry]) => [key, await walk(entry)])));
    }
    return item;
  };
  const structure = await walk(value);
  return [JSON.stringify(structure), ...buffers];
}

// Sets the shorter side that the image processor of a task pipeline resizes to. DETR resizes to 800 by default, so a
// 640 x 480 photo is scaled up to 1067 x 800: at 480, its own size, inference took a fifth of the time with the same
// detections (#126). The longest edge keeps the ratio the model's own limits have (1333 / 800 for DETR).
function setImageSize(taskPipeline, edge, task) {
  const processor = taskPipeline.processor?.image_processor ?? taskPipeline.processor;
  const size = processor?.size;
  if (!size || size.shortest_edge === undefined) {
    throw new Error(`image_size is not supported for ${task}: its image processor does not resize by the shorter side`);
  }
  const longest = size.longest_edge === undefined ? {} : { longest_edge: Math.round((size.longest_edge * edge) / size.shortest_edge) };
  processor.size = { ...size, shortest_edge: edge, ...longest };
}

export { toRawImage, adoptImages, packImages, setImageSize };
