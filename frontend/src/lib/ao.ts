/**
 * Cheap corner / contact-shadow AO from a binary mask.
 *
 * For each pixel inside the mask, return the L1 distance to the nearest
 * non-mask pixel, clamped to `maxDist`. Use that to darken tile pixels near
 * surface boundaries — gives the visual "grounded in corners" effect.
 *
 * Two-pass forward/backward (Felzenszwalb-style) — O(W·H).
 */
export function computeAOMap(
  maskRGBA: Uint8ClampedArray,
  W: number,
  H: number,
  maxDist: number = 12,
): Uint8Array {
  const INF = 1 << 14;
  const d = new Int32Array(W * H);

  // Init: inside-mask = INF, outside = 0.
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      d[row + x] = maskRGBA[(row + x) * 4] >= 128 ? INF : 0;
    }
  }

  // Forward pass (top-left → bottom-right).
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const i = row + x;
      if (d[i] === 0) continue;
      let best = d[i];
      if (x > 0)         best = Math.min(best, d[i - 1] + 1);
      if (y > 0)         best = Math.min(best, d[i - W] + 1);
      if (x > 0 && y > 0)best = Math.min(best, d[i - W - 1] + 1);   // diagonal
      if (x < W - 1 && y > 0) best = Math.min(best, d[i - W + 1] + 1);
      d[i] = best;
    }
  }
  // Backward pass (bottom-right → top-left).
  for (let y = H - 1; y >= 0; y--) {
    const row = y * W;
    for (let x = W - 1; x >= 0; x--) {
      const i = row + x;
      if (d[i] === 0) continue;
      let best = d[i];
      if (x < W - 1)        best = Math.min(best, d[i + 1] + 1);
      if (y < H - 1)        best = Math.min(best, d[i + W] + 1);
      if (x < W - 1 && y < H - 1) best = Math.min(best, d[i + W + 1] + 1);
      if (x > 0 && y < H - 1)     best = Math.min(best, d[i + W - 1] + 1);
      d[i] = best;
    }
  }

  // Clamp and pack into Uint8 (0..maxDist).
  const out = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) {
    out[i] = Math.min(d[i], maxDist);
  }
  return out;
}


/**
 * Convert AO distance to shading factor.
 *  dist = 0   → 0.65 (deep shadow at the surface boundary)
 *  dist = max → 1.00 (fully lit, far from edges)
 *
 * Tweakable via `floor` (the deepest shadow value).
 */
export function aoFactor(aoMap: Uint8Array, idx: number, maxDist: number, floor: number = 0.65): number {
  const d = aoMap[idx];
  return floor + (1 - floor) * (d / maxDist);
}
