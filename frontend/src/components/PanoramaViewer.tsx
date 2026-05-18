import { useCallback, useEffect, useRef, useState } from 'react';
import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import type { TileSettings } from '../types';
import { buildTileAtlas, type TileAtlas } from '../lib/tilePatterns';
import { computeAOMap, aoFactor } from '../lib/ao';
import { extractDirectionalLights, surfaceNormal, type DirLight } from '../lib/panoLights';

const AO_RADIUS = 16;

export type SurfaceName = string;

export interface PanoSurface {
  name: SurfaceName;
  label: string;
  maskUrl: string;
  maskData: ImageData | null;
  materialId: string | null;
  roughness?: number;   // PBR roughness of applied tile (0=glossy, 1=matte)
}

export interface RoomLayout {
  floorPolygon: [number, number][];
  roomHeightM: number;
  cameraHeightM: number;
}

export const SURFACE_LABELS: Record<string, string> = {
  floor: 'Floor',
  ceiling: 'Ceiling',
  wall_north: 'Back Wall',
  wall_south: 'Front Wall',
  wall_east: 'Right Wall',
  wall_west: 'Left Wall',
};

const COMP_W = 2048;
const COMP_H = 1024;

const LEGACY_ROOM_W = 4.5;
const LEGACY_ROOM_H = 2.8;
const LEGACY_ROOM_D = 5.0;

interface UVPoint {
  px: number;
  py: number;
  su: number;
  sv: number;
}

// Roughness is passed alongside the atlas — the atlas only carries pixels.

function dirFromEquirect(px: number, py: number): [number, number, number] {
  const theta = (px / COMP_W) * 2 * Math.PI;
  const phi = (py / COMP_H) * Math.PI;
  return [
    Math.sin(phi) * Math.sin(theta),
    Math.cos(phi),
    Math.sin(phi) * Math.cos(theta),
  ];
}

// --- UV mapping (unchanged geometry) ---

function buildUVMapLegacy(maskData: Uint8ClampedArray, name: SurfaceName): UVPoint[] {
  const halfWidth = LEGACY_ROOM_W / 2;
  const halfHeight = LEGACY_ROOM_H / 2;
  const halfDepth = LEGACY_ROOM_D / 2;
  const points: UVPoint[] = [];

  for (let py = 0; py < COMP_H; py++) {
    for (let px = 0; px < COMP_W; px++) {
      if (maskData[(py * COMP_W + px) * 4] < 128) continue;
      const [dx, dy, dz] = dirFromEquirect(px + 0.5, py + 0.5);
      let su = 0, sv = 0;
      switch (name) {
        case 'floor': { if (dy >= -1e-9) continue; const t = -halfHeight / dy; su = dx * t + halfWidth; sv = dz * t + halfDepth; break; }
        case 'ceiling': { if (dy <= 1e-9) continue; const t = halfHeight / dy; su = dx * t + halfWidth; sv = dz * t + halfDepth; break; }
        case 'wall_north': { if (dz >= -1e-9) continue; const t = -halfDepth / dz; su = dx * t + halfWidth; sv = dy * t + halfHeight; break; }
        case 'wall_south': { if (dz <= 1e-9) continue; const t = halfDepth / dz; su = dx * t + halfWidth; sv = dy * t + halfHeight; break; }
        case 'wall_east': { if (dx <= 1e-9) continue; const t = halfWidth / dx; su = dz * t + halfDepth; sv = dy * t + halfHeight; break; }
        case 'wall_west': { if (dx >= -1e-9) continue; const t = -halfWidth / dx; su = dz * t + halfDepth; sv = dy * t + halfHeight; break; }
        default: continue;
      }
      points.push({ px, py, su, sv });
    }
  }
  return points;
}

function buildUVMapPolygon(
  maskData: Uint8ClampedArray,
  name: SurfaceName,
  layout: RoomLayout,
): UVPoint[] {
  const points: UVPoint[] = [];
  const { floorPolygon, roomHeightM, cameraHeightM } = layout;
  const floorY = -cameraHeightM;
  const ceilY = roomHeightM - cameraHeightM;

  let minX = Infinity, minZ = Infinity;
  for (const [x, z] of floorPolygon) {
    if (x < minX) minX = x;
    if (z < minZ) minZ = z;
  }

  let edge: { p1: [number, number]; p2: [number, number]; length: number } | null = null;
  if (name.startsWith('wall_')) {
    const i = Number.parseInt(name.slice('wall_'.length), 10);
    if (!Number.isFinite(i) || i < 0 || i >= floorPolygon.length) return points;
    const p1 = floorPolygon[i];
    const p2 = floorPolygon[(i + 1) % floorPolygon.length];
    edge = { p1, p2, length: Math.hypot(p2[0] - p1[0], p2[1] - p1[1]) };
  }

  for (let py = 0; py < COMP_H; py++) {
    for (let px = 0; px < COMP_W; px++) {
      if (maskData[(py * COMP_W + px) * 4] < 128) continue;
      const [dx, dy, dz] = dirFromEquirect(px + 0.5, py + 0.5);
      let su = 0, sv = 0;

      if (name === 'floor') {
        if (dy >= -1e-9) continue;
        const t = floorY / dy;
        if (t <= 0) continue;
        su = t * dx - minX; sv = t * dz - minZ;
      } else if (name === 'ceiling') {
        if (dy <= 1e-9) continue;
        const t = ceilY / dy;
        if (t <= 0) continue;
        su = t * dx - minX; sv = t * dz - minZ;
      } else if (edge) {
        const { p1, p2, length } = edge;
        const ex = p2[0] - p1[0], ez = p2[1] - p1[1];
        const det = ex * dz - ez * dx;
        if (Math.abs(det) < 1e-9) continue;
        const t = (ex * p1[1] - ez * p1[0]) / det;
        const s = (dx * p1[1] - dz * p1[0]) / det;
        if (t <= 0 || s < -1e-6 || s > 1 + 1e-6) continue;
        const hitY = t * dy;
        if (hitY < floorY - 1e-3 || hitY > ceilY + 1e-3) continue;
        su = s * length; sv = hitY - floorY;
      } else {
        continue;
      }

      points.push({ px, py, su, sv });
    }
  }
  return points;
}

function buildUVMap(maskData: Uint8ClampedArray, name: SurfaceName, layout: RoomLayout | null): UVPoint[] {
  if (layout) return buildUVMapPolygon(maskData, name, layout);
  return buildUVMapLegacy(maskData, name);
}

// Tile pattern building lives in ../lib/tilePatterns (shared with Room2DViewer).

// ---------------------------------------------------------------------------
// paintSurface — PBR-aware rendering engine
// ---------------------------------------------------------------------------
/**
 * Physically-Based Rendering for the panorama tile compositor.
 *
 * Roughness drives every shading decision:
 *
 *  GLOSSY (roughness < 0.25) — marble, polished porcelain, onyx
 *    • Wide dynamic range [0.08, 4.0] — deep shadows AND dazzling reflections
 *    • Strong specular (threshold 1.4× mean, up to 90 % blend)
 *    • Light-color cast 18 % — glossy tiles pick up room warmth/coolness
 *    • Narrow bevel shadow (tiles feel polished flat)
 *    • Low micro-variation (polished surfaces are uniform)
 *
 *  SATIN (roughness 0.25–0.65) — travertine, ceramic, subway, hex
 *    • Medium range [0.15, 2.8]
 *    • Moderate specular (threshold 1.7×, up to 55 %)
 *    • Light-cast 12 %
 *    • Standard bevel
 *
 *  MATTE (roughness > 0.65) — brick, concrete, plaster, terracotta
 *    • Narrow range [0.28, 1.85] — flat Lambertian, no bright spots
 *    • No specular
 *    • Light-cast 6 % — matte surfaces barely reflect light color
 *    • Strong bevel shadow (visible grout depth)
 *    • Higher micro-variation (rough surfaces have more texture randomness)
 */
function paintSurface(
  outputData: Uint8ClampedArray,
  panoramaData: Uint8ClampedArray,
  uvMap: UVPoint[],
  tilePattern: TileAtlas,
  roughness: number,
  aoMap: Uint8Array | null,
  lights: DirLight[],
  normal: [number, number, number],
): void {
  if (uvMap.length === 0) return;

  // ── PBR parameter tables driven by roughness ──────────────────────────────
  const shadeLo   = roughness < 0.25 ? 0.08  : roughness < 0.65 ? 0.15  : 0.28;
  const shadeHi   = roughness < 0.25 ? 4.0   : roughness < 0.65 ? 2.8   : 1.85;
  const specThreshFactor = roughness < 0.25 ? 1.35 : roughness < 0.65 ? 1.65 : 99;
  const specMaxStr       = roughness < 0.25 ? 0.90 : roughness < 0.65 ? 0.55 : 0.0;
  const castInfluence    = roughness < 0.25 ? 0.18 : roughness < 0.65 ? 0.12 : 0.06;
  const microAmp         = roughness < 0.25 ? 0.03 : roughness < 0.65 ? 0.06 : 0.09;
  const groutDark        = roughness < 0.25 ? 0.78 : roughness < 0.65 ? 0.70 : 0.60;
  const bevelFrac        = roughness < 0.25 ? 0.07 : roughness < 0.65 ? 0.10 : 0.14;

  // ── Pass 1: gather surface lighting statistics (sampled) ──────────────────
  const stride = Math.max(1, Math.floor(uvMap.length / 1500));
  let sumL = 0, n = 0;
  let brightR = 0, brightG = 0, brightB = 0, brightN = 0;
  // Detect light direction from bright-pixel center-of-mass
  let brightSumX = 0, brightSumY = 0;

  for (let i = 0; i < uvMap.length; i += stride) {
    const { px, py } = uvMap[i];
    const idx = (py * COMP_W + px) * 4;
    const r = panoramaData[idx], g = panoramaData[idx + 1], b = panoramaData[idx + 2];
    const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sumL += lum; n++;
    if (lum > 180) {
      brightR += r; brightG += g; brightB += b; brightN++;
      brightSumX += px; brightSumY += py;
    }
  }

  const meanL = Math.max(1, sumL / n);

  // Light color cast
  let castR = 1, castG = 1, castB = 1;
  if (brightN > 5) {
    const bMean = (brightR + brightG + brightB) / (3 * brightN);
    if (bMean > 1) {
      castR = (brightR / brightN) / bMean;
      castG = (brightG / brightN) / bMean;
      castB = (brightB / brightN) / bMean;
    }
  }

  // Dominant light direction (0..1 in UV space)
  const lightCX = brightN > 0 ? brightSumX / brightN / COMP_W : 0.5;
  const lightCY = brightN > 0 ? brightSumY / brightN / COMP_H : 0.3;

  const {
    data: pat, width: pW, height: pH,
    tileWidthM: twM, tileHeightM: thM,
    groutRGB: [gR, gG, gB],
    drawW, drawH, cellW, cellH,
  } = tilePattern;

  const bevelW = drawW * bevelFrac;
  const bevelH = drawH * bevelFrac;

  // ── Pass 2: per-pixel PBR shading ─────────────────────────────────────────
  for (const { px, py, su, sv } of uvMap) {
    const origIdx = (py * COMP_W + px) * 4;
    const oR = panoramaData[origIdx];
    const oG = panoramaData[origIdx + 1];
    const oB = panoramaData[origIdx + 2];
    const oL = 0.2126 * oR + 0.7152 * oG + 0.0722 * oB;

    // ── Sample tile pattern ──────────────────────────────────────────────────
    const uFull = ((su / twM) % 1 + 1) % 1;
    const vFull = ((sv / thM) % 1 + 1) % 1;
    const srcX = Math.min(Math.floor(uFull * pW), pW - 1);
    const srcY = Math.min(Math.floor(vFull * pH), pH - 1);
    const si = (srcY * pW + srcX) * 4;
    const tR = pat[si], tG = pat[si + 1], tB = pat[si + 2];

    // ── Grout detection ──────────────────────────────────────────────────────
    const cDist = Math.abs(tR - gR) + Math.abs(tG - gG) + Math.abs(tB - gB);
    const isGrout = cDist < 28;

    // ── Bevel shadow (stronger for matte, shallower for glossy) ─────────────
    let bevelFactor = 1.0;
    if (!isGrout) {
      const uCell = (uFull * pW) % cellW;
      const vCell = (vFull * pH) % cellH;
      const edgeDist = Math.min(uCell, drawW - uCell, vCell, drawH - vCell);
      if (edgeDist < bevelW) {
        const darkEdge = roughness < 0.25 ? 0.88 : roughness < 0.65 ? 0.82 : 0.74;
        bevelFactor = darkEdge + (1 - darkEdge) * (edgeDist / bevelW);
      }
    }

    // ── Per-tile micro-variation ─────────────────────────────────────────────
    const tidU = Math.floor(su / twM + 10000);
    const tidV = Math.floor(sv / thM + 10000);
    const hv = Math.sin(tidU * 127.1 + tidV * 311.7) * 43758.5453;
    const micro = 1.0 - microAmp / 2 + microAmp * (hv - Math.floor(hv));

    // ── Diffuse shading (photo luminance → tile shade) ───────────────────────
    const shade = Math.max(shadeLo, Math.min(shadeHi, oL / meanL));

    // ── Directional highlight for glossy tiles ───────────────────────────────
    // Pixels closer to the detected light source get a gentle extra boost
    let directional = 1.0;
    if (roughness < 0.4) {
      const dx = px / COMP_W - lightCX;
      const dy = py / COMP_H - lightCY;
      const dist2 = dx * dx + dy * dy;
      directional = 1.0 + (roughness < 0.25 ? 0.15 : 0.08) * Math.exp(-dist2 * 8);
    }

    // ── Specular highlight ───────────────────────────────────────────────────
    const maxC = Math.max(oR, oG, oB), minC = Math.min(oR, oG, oB);
    const sat = maxC - minC;
    const specThresh = meanL * specThreshFactor;
    const specStrength = specMaxStr > 0 && oL > specThresh && sat < 50
      ? Math.min(specMaxStr, (oL - specThresh) / (meanL * 0.7) * specMaxStr)
      : 0;

    // ── Grout ────────────────────────────────────────────────────────────────
    const groutMul = isGrout ? groutDark : 1.0;

    // ── Corner AO ────────────────────────────────────────────────────────────
    // Darken tile pixels near the surface boundary (where floor meets wall,
    // wall meets ceiling, etc.) — a "contact shadow" that grounds the tiles.
    // Skip for glossy tiles where AO reads as smudge.
    const aoF = aoMap && roughness > 0.2
      ? aoFactor(aoMap, py * COMP_W + px, AO_RADIUS, roughness > 0.65 ? 0.55 : 0.72)
      : 1.0;

    // ── Combine ──────────────────────────────────────────────────────────────
    const baseMul = shade * micro * bevelFactor * groutMul * directional * aoF;
    const baseR = tR * baseMul * (1 - castInfluence + castInfluence * castR);
    const baseG = tG * baseMul * (1 - castInfluence + castInfluence * castG);
    const baseB = tB * baseMul * (1 - castInfluence + castInfluence * castB);

    // Specular: lerp base toward original bright pixel (for glossy only)
    let outR = baseR + (oR - baseR) * specStrength;
    let outG = baseG + (oG - baseG) * specStrength;
    let outB = baseB + (oB - baseB) * specStrength;

    // ── Image-based PBR for glossy/satin surfaces ───────────────────────────
    // Two contributions on top of the image-derived diffuse:
    //
    //  (a) HDRI mirror reflection — sample the panorama at the reflection
    //      direction, multiplied by a Fresnel-ish factor. Gives a real
    //      mirror-of-the-room look on polished marble.
    //
    //  (b) Phong specular highlights from extracted directional lights —
    //      adds the bright pin-points where bulbs / windows hit a glossy
    //      surface, even if those exact bright pixels aren't visible in
    //      the original photo from this exact viewpoint.
    if (roughness < 0.7) {
      // View / ray
      const theta = ((px + 0.5) / COMP_W) * 2 * Math.PI;
      const phi   = ((py + 0.5) / COMP_H) * Math.PI;
      const sp = Math.sin(phi);
      const ix = sp * Math.sin(theta);   // incident ray (camera→surface)
      const iy = Math.cos(phi);
      const iz = sp * Math.cos(theta);
      const vx = -ix, vy = -iy, vz = -iz;  // view (surface→camera)

      // (a) Mirror reflection: R = I - 2(N·I)N, sample pano at R.
      const ni = ix * normal[0] + iy * normal[1] + iz * normal[2];
      const rx = ix - 2 * ni * normal[0];
      const ry = iy - 2 * ni * normal[1];
      const rz = iz - 2 * ni * normal[2];
      // Convert R back to equirect pixel coords.
      const rPhi = Math.acos(Math.max(-1, Math.min(1, ry)));
      let rTheta = Math.atan2(rx, rz);
      if (rTheta < 0) rTheta += 2 * Math.PI;
      const rPx = Math.min(COMP_W - 1, Math.floor((rTheta / (2 * Math.PI)) * COMP_W));
      const rPy = Math.min(COMP_H - 1, Math.floor((rPhi / Math.PI) * COMP_H));
      const rIdx = (rPy * COMP_W + rPx) * 4;
      const envR = panoramaData[rIdx];
      const envG = panoramaData[rIdx + 1];
      const envB = panoramaData[rIdx + 2];

      // Fresnel-ish: stronger at grazing angles. cosTheta = N·V.
      const ndv = Math.max(0, normal[0] * vx + normal[1] * vy + normal[2] * vz);
      const fresnel = 0.04 + (1 - 0.04) * Math.pow(1 - ndv, 5);
      // Mirror weight: roughness 0 → ~0.55 reflection; roughness 0.7 → 0
      const mirrorBase =
        roughness < 0.10 ? 0.55 :
        roughness < 0.25 ? 0.42 :
        roughness < 0.45 ? 0.22 :
        roughness < 0.65 ? 0.10 : 0.0;
      const mirror = mirrorBase * fresnel;
      outR = outR * (1 - mirror) + envR * mirror;
      outG = outG * (1 - mirror) + envG * mirror;
      outB = outB * (1 - mirror) + envB * mirror;

      // (b) Phong sparkles from extracted lights.
      if (lights.length > 0) {
        const exp =
          roughness < 0.25 ? 220 :
          roughness < 0.45 ? 80  :
          roughness < 0.65 ? 28  : 10;
        const weight =
          roughness < 0.25 ? 110 :
          roughness < 0.45 ? 70  :
          roughness < 0.65 ? 38  : 16;

        let specR = 0, specG = 0, specB = 0;
        for (let li = 0; li < lights.length; li++) {
          const L = lights[li];
          const hx = L.dir[0] + vx;
          const hy = L.dir[1] + vy;
          const hz = L.dir[2] + vz;
          const hl = Math.sqrt(hx * hx + hy * hy + hz * hz);
          if (hl < 1e-6) continue;
          const nh = (hx * normal[0] + hy * normal[1] + hz * normal[2]) / hl;
          if (nh <= 0) continue;
          const s = Math.pow(nh, exp) * L.intensity * weight;
          specR += s * L.color[0];
          specG += s * L.color[1];
          specB += s * L.color[2];
        }
        outR += specR;
        outG += specG;
        outB += specB;
      }
    }

    outputData[origIdx]     = outR < 0 ? 0 : outR > 255 ? 255 : outR;
    outputData[origIdx + 1] = outG < 0 ? 0 : outG > 255 ? 255 : outG;
    outputData[origIdx + 2] = outB < 0 ? 0 : outB > 255 ? 255 : outB;
    outputData[origIdx + 3] = 255;
  }
}

// ---------------------------------------------------------------------------
// Composite hook — loads panorama, builds UV maps, drives repaints
// ---------------------------------------------------------------------------
function usePanoComposite(
  panoramaUrl: string,
  surfaces: PanoSurface[],
  tileImages: Map<string, HTMLImageElement>,
  tileSettings: TileSettings,
  layout: RoomLayout | null,
): { texture: THREE.CanvasTexture | null; loading: boolean; compositeCanvas: HTMLCanvasElement | null } {
  const panoramaDataRef = useRef<ImageData | null>(null);
  const uvMapsRef = useRef<Map<SurfaceName, UVPoint[]>>(new Map());
  const aoMapsRef = useRef<Map<SurfaceName, Uint8Array>>(new Map());
  const lightsRef = useRef<DirLight[]>([]);
  const loadedMaskKeysRef = useRef<Set<string>>(new Set());
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const textureRef = useRef<THREE.CanvasTexture | null>(null);
  const [version, setVersion] = useState(0);
  const [loading, setLoading] = useState(true);

  const bumpVersion = useCallback(() => setVersion((v) => v + 1), []);

  // Load base panorama
  useEffect(() => {
    setLoading(true);
    const image = new Image();
    image.crossOrigin = 'anonymous';
    image.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = COMP_W; canvas.height = COMP_H;
      const ctx = canvas.getContext('2d')!;
      ctx.drawImage(image, 0, 0, COMP_W, COMP_H);
      panoramaDataRef.current = ctx.getImageData(0, 0, COMP_W, COMP_H);
      // Extract scene lights once per panorama so paintSurface can render
      // proper directional specular reflections.
      lightsRef.current = extractDirectionalLights(
        panoramaDataRef.current.data, COMP_W, COMP_H, 5,
      );
      if (!canvasRef.current) {
        const out = document.createElement('canvas');
        out.width = COMP_W; out.height = COMP_H;
        canvasRef.current = out;
      }
      bumpVersion();
    };
    image.src = panoramaUrl;
  }, [panoramaUrl, bumpVersion]);

  // Load surface masks and build UV maps + AO maps
  useEffect(() => {
    loadedMaskKeysRef.current.clear();
    uvMapsRef.current.clear();
    aoMapsRef.current.clear();

    surfaces.forEach((surface) => {
      const key = `${surface.name}:${surface.maskUrl}`;
      if (loadedMaskKeysRef.current.has(key)) return;
      loadedMaskKeysRef.current.add(key);

      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        const canvas = document.createElement('canvas');
        canvas.width = COMP_W; canvas.height = COMP_H;
        const ctx = canvas.getContext('2d')!;
        ctx.drawImage(img, 0, 0, COMP_W, COMP_H);
        const maskImage = ctx.getImageData(0, 0, COMP_W, COMP_H);
        uvMapsRef.current.set(surface.name, buildUVMap(maskImage.data, surface.name, layout));
        aoMapsRef.current.set(surface.name, computeAOMap(maskImage.data, COMP_W, COMP_H, AO_RADIUS));
        bumpVersion();
      };
      img.src = surface.maskUrl;
    });
  }, [surfaces, layout, bumpVersion]);

  // Repaint whenever version / surfaces / settings change
  useEffect(() => {
    const panoramaData = panoramaDataRef.current;
    const outputCanvas = canvasRef.current;
    if (!panoramaData || !outputCanvas) return;

    const outputPixels = new Uint8ClampedArray(panoramaData.data);

    surfaces.forEach((surface) => {
      if (!surface.materialId) return;
      const tileImage = tileImages.get(surface.materialId);
      const uvMap = uvMapsRef.current.get(surface.name);
      if (!tileImage || !uvMap) return;

      const tilePattern = buildTileAtlas(tileImage, tileSettings);
      const aoMap = aoMapsRef.current.get(surface.name) ?? null;
      const normal = surfaceNormal(surface.name, layout?.floorPolygon ?? null);
      paintSurface(
        outputPixels, panoramaData.data, uvMap, tilePattern,
        surface.roughness ?? 0.5, aoMap,
        lightsRef.current, normal,
      );
    });

    const ctx = outputCanvas.getContext('2d')!;
    ctx.putImageData(new ImageData(outputPixels, COMP_W, COMP_H), 0, 0);

    if (!textureRef.current) {
      textureRef.current = new THREE.CanvasTexture(outputCanvas);
      textureRef.current.colorSpace = THREE.SRGBColorSpace;
    } else {
      textureRef.current.needsUpdate = true;
    }

    setLoading(false);
  }, [version, surfaces, tileImages, tileSettings]);

  useEffect(() => () => { textureRef.current?.dispose(); }, []);

  return { texture: textureRef.current, loading, compositeCanvas: canvasRef.current };
}

// ---------------------------------------------------------------------------
// Three.js panorama sphere
// ---------------------------------------------------------------------------
function PanoSphere({
  texture,
  onSphereClick,
}: {
  texture: THREE.CanvasTexture | null;
  onSphereClick?: (px: number, py: number, isNeg: boolean) => void;
}) {
  const materialRef = useRef<THREE.MeshBasicMaterial>(null);

  useEffect(() => {
    if (!materialRef.current || !texture) return;
    materialRef.current.map = texture;
    materialRef.current.needsUpdate = true;
  }, [texture]);

  return (
    <mesh
      scale={[-1, 1, 1]}
      onClick={(e) => {
        if (!onSphereClick || !e.uv) return;
        e.stopPropagation();
        // UV.x = longitude fraction; sphere is mirrored on X so we flip it.
        // UV.y = latitude fraction from bottom to top in three.js sphere geometry,
        // but the equirect image has y going top-to-bottom — invert.
        const u = 1 - e.uv.x;
        const v = 1 - e.uv.y;
        const px = Math.max(0, Math.min(COMP_W - 1, Math.floor(u * COMP_W)));
        const py = Math.max(0, Math.min(COMP_H - 1, Math.floor(v * COMP_H)));
        const ev = (e as unknown as { nativeEvent?: MouseEvent }).nativeEvent;
        const isNeg = !!(ev && (ev.shiftKey || ev.button === 2 || ev.ctrlKey));
        onSphereClick(px, py, isNeg);
      }}
      onContextMenu={(e) => {
        if (!onSphereClick || !e.uv) return;
        e.stopPropagation();
        (e as unknown as { nativeEvent?: { preventDefault: () => void } })
          .nativeEvent?.preventDefault?.();
        const u = 1 - e.uv.x;
        const v = 1 - e.uv.y;
        const px = Math.max(0, Math.min(COMP_W - 1, Math.floor(u * COMP_W)));
        const py = Math.max(0, Math.min(COMP_H - 1, Math.floor(v * COMP_H)));
        onSphereClick(px, py, true);
      }}
    >
      <sphereGeometry args={[50, 64, 32]} />
      <meshBasicMaterial ref={materialRef} side={THREE.BackSide} depthWrite={false} />
    </mesh>
  );
}


// World-space marker dot for a click at panorama pixel (px, py).
// Placed just inside the sphere so the camera (at origin) sees it.
function ClickMarker({ px, py, color }: { px: number; py: number; color: string }) {
  const theta = ((px + 0.5) / COMP_W) * 2 * Math.PI;
  const phi = ((py + 0.5) / COMP_H) * Math.PI;
  const R = 47;
  const x = -R * Math.sin(phi) * Math.sin(theta);     // negate to match scale=[-1,1,1]
  const y = R * Math.cos(phi);
  const z = R * Math.sin(phi) * Math.cos(theta);
  return (
    <mesh position={[x, y, z]} renderOrder={999}>
      <sphereGeometry args={[1.4, 16, 12]} />
      <meshBasicMaterial color={color} depthTest={false} transparent opacity={0.95} />
    </mesh>
  );
}

// ---------------------------------------------------------------------------
// Public component
// ---------------------------------------------------------------------------
export interface PanoramaViewerProps {
  panoramaUrl: string;
  surfaces: PanoSurface[];
  tileImages: Map<string, HTMLImageElement>;
  tileSettings: TileSettings;
  selectedSurface: SurfaceName | null;
  layout?: RoomLayout | null;
  onCompositeCanvas?: (canvas: HTMLCanvasElement) => void;
}

function extractPanoramaId(panoramaUrl: string): string | null {
  // Expected: /static/pano_bathroom/room_panorama.jpg → "pano_bathroom"
  const m = panoramaUrl.match(/\/static\/(pano_[^/]+)\//);
  return m ? m[1] : null;
}

export default function PanoramaViewer({
  panoramaUrl,
  surfaces,
  tileImages,
  tileSettings,
  selectedSurface,
  layout = null,
  onCompositeCanvas,
}: PanoramaViewerProps) {
  // Interactive SAM2 click-refinement.
  const [refineMode, setRefineMode] = useState(false);
  const [posClicks, setPosClicks] = useState<[number, number][]>([]);
  const [negClicks, setNegClicks] = useState<[number, number][]>([]);
  const [refining, setRefining] = useState(false);
  // Per-surface mask URL override (cache-busted after a refine).
  const [maskOverrides, setMaskOverrides] = useState<Map<string, string>>(new Map());

  const panoramaId = extractPanoramaId(panoramaUrl);

  const effectiveSurfaces = surfaces.map(s => ({
    ...s,
    maskUrl: maskOverrides.get(s.name) ?? s.maskUrl,
  }));

  const { texture, loading, compositeCanvas } = usePanoComposite(
    panoramaUrl, effectiveSurfaces, tileImages, tileSettings, layout,
  );

  useEffect(() => {
    if (compositeCanvas && onCompositeCanvas) onCompositeCanvas(compositeCanvas);
  }, [compositeCanvas, onCompositeCanvas]);

  const handleSphereClick = useCallback(
    (px: number, py: number, isNeg: boolean) => {
      if (!refineMode || !selectedSurface) return;
      if (isNeg) {
        setNegClicks(prev => [...prev, [px, py]]);
      } else {
        setPosClicks(prev => [...prev, [px, py]]);
      }
    },
    [refineMode, selectedSurface],
  );

  const applyRefinement = useCallback(async () => {
    if (!selectedSurface || !panoramaId) return;
    if (posClicks.length === 0 && negClicks.length === 0) return;
    setRefining(true);
    try {
      const res = await fetch('/api/segments/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_kind: 'panorama',
          target_id: panoramaId,
          surface_name: selectedSurface,
          positive_points: posClicks,
          negative_points: negClicks,
          // Keep ViTMatte off for panoramas — the current renderer uses a
          // binary > 128 threshold; alpha mattes don't add visible value
          // here yet.
          apply_matting: false,
        }),
      });
      if (!res.ok) throw new Error(`refine failed: ${res.status}`);
      const data = await res.json();
      setMaskOverrides(prev => {
        const next = new Map(prev);
        next.set(selectedSurface, data.mask_url);
        return next;
      });
      setPosClicks([]);
      setNegClicks([]);
    } catch (err) {
      console.error(err);
    } finally {
      setRefining(false);
    }
  }, [selectedSurface, panoramaId, posClicks, negClicks]);

  const clearClicks = useCallback(() => {
    setPosClicks([]);
    setNegClicks([]);
  }, []);

  const toggleRefineMode = useCallback(() => {
    setRefineMode(m => !m);
    setPosClicks([]);
    setNegClicks([]);
  }, []);

  return (
    <div className="relative h-full w-full bg-zinc-950">
      {loading && (
        <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center">
          <div className="flex items-center gap-2 bg-black/70 backdrop-blur-sm rounded-full px-4 py-2 text-sm text-white">
            <svg className="animate-spin" width="14" height="14" viewBox="0 0 14 14" fill="none">
              <circle cx="7" cy="7" r="6" stroke="white" strokeWidth="1.5" strokeDasharray="10 10" strokeLinecap="round"/>
            </svg>
            Loading panorama…
          </div>
        </div>
      )}

      <Canvas
        gl={{ antialias: true }}
        camera={{ position: [0.01, 0, 0.01], fov: 75, near: 0.1, far: 200 }}
      >
        <PanoSphere texture={texture} onSphereClick={handleSphereClick} />
        {refineMode && posClicks.map(([px, py], i) => (
          <ClickMarker key={`p${i}`} px={px} py={py} color="#22c55e" />
        ))}
        {refineMode && negClicks.map(([px, py], i) => (
          <ClickMarker key={`n${i}`} px={px} py={py} color="#ef4444" />
        ))}
        <OrbitControls
          enablePan={false}
          enableZoom={true}
          rotateSpeed={-0.3}
          zoomSpeed={0.5}
          target={[0, 0, 0]}
          minPolarAngle={0.1}
          maxPolarAngle={Math.PI - 0.1}
          minDistance={0.1}
          maxDistance={20}
        />
      </Canvas>

      <div className="pointer-events-none absolute bottom-3 right-3 text-[10px] text-white/30 bg-black/30 backdrop-blur-sm px-2.5 py-1 rounded-full">
        {refineMode ? 'Click: add · Shift/right-click: remove' : 'Drag · Scroll to zoom'}
      </div>

      {/* Refine-mode floating control panel (visible only when a surface is selected) */}
      {selectedSurface && panoramaId && (
        <div className="absolute top-3 right-3 flex flex-col gap-1.5 z-20">
          <button
            onClick={toggleRefineMode}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium border backdrop-blur-md transition-all ${
              refineMode
                ? 'border-blue-400 bg-blue-500/30 text-blue-100'
                : 'border-zinc-600/60 bg-zinc-900/70 text-zinc-300 hover:border-zinc-500 hover:text-zinc-100'
            }`}
            disabled={refining}
          >
            {refineMode ? '✕ Exit refine' : '✎ Refine mask'}
          </button>
          {refineMode && (
            <div className="bg-zinc-900/85 backdrop-blur-md border border-zinc-600/60 rounded-lg px-3 py-2.5 text-xs text-zinc-200 space-y-2 w-56">
              <div className="text-[10px] text-zinc-400 leading-snug">
                Refining&nbsp;
                <span className="text-zinc-200">{selectedSurface}</span>
                <br />
                Click = add. Shift/right-click = remove.
              </div>
              <div className="flex gap-3 text-[11px]">
                <span className="flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full bg-green-500" />{posClicks.length}
                </span>
                <span className="flex items-center gap-1">
                  <span className="w-2 h-2 rounded-full bg-red-500" />{negClicks.length}
                </span>
              </div>
              <div className="flex gap-1.5">
                <button
                  onClick={applyRefinement}
                  disabled={refining || (posClicks.length === 0 && negClicks.length === 0)}
                  className="flex-1 px-2.5 py-1.5 rounded-md text-[11px] font-medium bg-blue-500 hover:bg-blue-400 text-white disabled:bg-zinc-700 disabled:text-zinc-500 disabled:cursor-not-allowed"
                >
                  {refining ? 'Working…' : 'Apply'}
                </button>
                <button
                  onClick={clearClicks}
                  disabled={refining || (posClicks.length === 0 && negClicks.length === 0)}
                  className="px-2.5 py-1.5 rounded-md text-[11px] bg-zinc-700 hover:bg-zinc-600 text-zinc-200 disabled:opacity-50"
                >
                  Clear
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
