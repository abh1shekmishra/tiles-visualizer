/**
 * Extract directional light sources from an equirectangular panorama.
 *
 * Algorithm: downsample to ~256×128 luminance map, find local-maxima peaks
 * brighter than mean × 1.5, cluster ones within `mergeRadius` of each other,
 * keep the top-N. Each light gets a world-space direction (via the equirect
 * mapping), a color sampled from a small patch, and an intensity score.
 *
 * These are used by the surface shader to add a synthesized directional
 * specular highlight on top of the image-based diffuse — gives glossy floors
 * proper "highlight that follows the light", not just an ad-hoc bright-blob
 * lookup.
 */

export interface DirLight {
  /** Unit vector pointing FROM light TO the room center (camera) in world coords */
  dir: [number, number, number];
  /** Normalized color [0,1] */
  color: [number, number, number];
  /** Brightness in [0,1] */
  intensity: number;
}

export function extractDirectionalLights(
  pano: Uint8ClampedArray,
  W: number,
  H: number,
  count: number = 5,
): DirLight[] {
  const dsW = 256;
  const dsH = 128;
  const lum = new Float32Array(dsW * dsH);

  for (let y = 0; y < dsH; y++) {
    const srcY = Math.min(Math.floor(((y + 0.5) * H) / dsH), H - 1);
    for (let x = 0; x < dsW; x++) {
      const srcX = Math.min(Math.floor(((x + 0.5) * W) / dsW), W - 1);
      const i = (srcY * W + srcX) * 4;
      lum[y * dsW + x] =
        0.2126 * pano[i] + 0.7152 * pano[i + 1] + 0.0722 * pano[i + 2];
    }
  }

  let mean = 0;
  for (let i = 0; i < lum.length; i++) mean += lum[i];
  mean /= lum.length;
  const threshold = Math.max(190, mean * 1.5);

  type Peak = { x: number; y: number; lum: number };
  const peaks: Peak[] = [];
  for (let y = 1; y < dsH - 1; y++) {
    for (let x = 1; x < dsW - 1; x++) {
      const l = lum[y * dsW + x];
      if (l < threshold) continue;
      let isMax = true;
      for (let dy = -1; dy <= 1 && isMax; dy++) {
        for (let dx = -1; dx <= 1 && isMax; dx++) {
          if (dx === 0 && dy === 0) continue;
          if (lum[(y + dy) * dsW + (x + dx)] > l) isMax = false;
        }
      }
      if (isMax) peaks.push({ x, y, lum: l });
    }
  }
  peaks.sort((a, b) => b.lum - a.lum);

  const mergeRadius2 = 25 * 25;
  const out: DirLight[] = [];
  for (const p of peaks) {
    if (out.length >= count) break;

    // Convert peak to world direction.
    const px = ((p.x + 0.5) * W) / dsW;
    const py = ((p.y + 0.5) * H) / dsH;
    const theta = (px / W) * 2 * Math.PI;
    const phi = (py / H) * Math.PI;
    const dx = Math.sin(phi) * Math.sin(theta);
    const dy = Math.cos(phi);
    const dz = Math.sin(phi) * Math.cos(theta);

    // Merge with an existing light if directions are close.
    let merged = false;
    for (const existing of out) {
      const ddx = dx - existing.dir[0];
      const ddy = dy - existing.dir[1];
      const ddz = dz - existing.dir[2];
      if (ddx * ddx + ddy * ddy + ddz * ddz < 0.04 * 4) {
        merged = true;
        break;
      }
    }
    if (merged) continue;
    void mergeRadius2;

    // Sample color from a small patch around the peak.
    let cR = 0, cG = 0, cB = 0, n = 0;
    const radius = 4;
    const cx = Math.floor(px);
    const cy = Math.floor(py);
    for (let oy = -radius; oy <= radius; oy++) {
      for (let ox = -radius; ox <= radius; ox++) {
        const sx = cx + ox;
        const sy = cy + oy;
        if (sx < 0 || sx >= W || sy < 0 || sy >= H) continue;
        const i = (sy * W + sx) * 4;
        cR += pano[i]; cG += pano[i + 1]; cB += pano[i + 2];
        n++;
      }
    }
    if (n > 0) { cR /= n; cG /= n; cB /= n; }

    out.push({
      dir: [dx, dy, dz],
      color: [cR / 255, cG / 255, cB / 255],
      intensity: Math.min(1, p.lum / 255),
    });
  }

  return out;
}


/**
 * Per-surface unit normal (world space). Camera convention:
 *   x = east, y = up, z = forward (toward seam at u=0)
 * Floor faces UP, ceiling faces DOWN, walls face INTO the room.
 */
export function surfaceNormal(
  name: string,
  floorPolygon: [number, number][] | null,
): [number, number, number] {
  if (name === 'floor') return [0, 1, 0];
  if (name === 'ceiling') return [0, -1, 0];
  if (!name.startsWith('wall_')) return [0, 1, 0];

  const idx = Number.parseInt(name.slice(5), 10);
  if (!floorPolygon || idx < 0 || idx >= floorPolygon.length) return [0, 0, 1];
  const p1 = floorPolygon[idx];
  const p2 = floorPolygon[(idx + 1) % floorPolygon.length];
  // Edge in xz: (ex, ez). Inward normal is perpendicular, pointing toward
  // the polygon centroid.
  const ex = p2[0] - p1[0];
  const ez = p2[1] - p1[1];
  // Two perpendiculars: (-ez, ex) and (ez, -ex). Pick the one pointing
  // toward the centroid.
  let cx = 0, cz = 0;
  for (const [x, z] of floorPolygon) { cx += x; cz += z; }
  cx /= floorPolygon.length; cz /= floorPolygon.length;
  const midX = (p1[0] + p2[0]) / 2;
  const midZ = (p1[1] + p2[1]) / 2;
  const toCenterX = cx - midX;
  const toCenterZ = cz - midZ;
  const n1x = -ez, n1z = ex;
  const dot = n1x * toCenterX + n1z * toCenterZ;
  const sign = dot >= 0 ? 1 : -1;
  const nx = -ez * sign;
  const nz = ex * sign;
  const len = Math.hypot(nx, nz) || 1;
  return [nx / len, 0, nz / len];
}
