import { describe, it, expect } from 'vitest';
import { cosineSimilarity, cosineSimilarityBatch } from './similarity.js';

describe('similarity', () => {
  it('should compute cosine similarity', () => {
    expect(cosineSimilarity([1, 0, 0], [1, 0, 0])).toBe(1);
    expect(cosineSimilarity([1, 0, 0], [0, 1, 0])).toBe(0);
  });

  it('should compute batch cosine similarity', () => {
    const scores = cosineSimilarityBatch([1, 0, 0], [
      [1, 0, 0],
      [0, 1, 0]
    ]);

    expect(scores).toEqual([1, 0]);
  });
});
