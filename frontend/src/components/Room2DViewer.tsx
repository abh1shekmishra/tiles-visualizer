import { useCallback, useEffect, useRef, useState } from 'react';
import type { Room2DOption } from '../hooks/useApi';
import { loadImage } from '../hooks/useApi';
import type { MaterialInfo, TileSettings } from '../types';
import { DEFAULT_TILE_SETTINGS } from '../types';
import ViewerLayout from './ViewerLayout';
import CompareView from './CompareView';
import type { SurfaceEntry } from './SurfacePanel';

// ── Tile pattern (same logic as PanoramaViewer) ─────────────────────────────

function parseHexColor(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  if (h.length === 6) return [parseInt(h.slice(0,2),16), parseInt(h.slice(2,4),16), parseInt(h.slice(4,6),16)];
  return [128, 128, 128];
}

interface TilePattern {
  data: Uint8ClampedArray; width: number; height: number;
  groutRGB: [number,number,number];
  cellW: number; cellH: number; drawW: number; drawH: number;
}

function buildTilePattern(tileImg: HTMLImageElement, settings: TileSettings): TilePattern {
  const tilePixels = 256;
  const aspect = settings.heightMm / settings.widthMm;
  const cellW = tilePixels;
  const cellH = Math.round(tilePixels * aspect);
  const groutPx = Math.max(1, Math.round((settings.groutWidthMm / settings.widthMm) * tilePixels));
  const drawW = cellW - groutPx, drawH = cellH - groutPx;
  const isBrick = settings.layout === 'brick';
  const pW = isBrick ? cellW * 2 : cellW;
  const pH = isBrick ? cellH * 2 : cellH;
  const canvas = document.createElement('canvas');
  canvas.width = pW; canvas.height = pH;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = settings.groutColor;
  ctx.fillRect(0, 0, pW, pH);
  if (isBrick) {
    ctx.drawImage(tileImg, 0, 0, drawW, drawH);
    ctx.drawImage(tileImg, cellW, 0, drawW, drawH);
    const half = Math.round(cellW / 2);
    ctx.drawImage(tileImg, half, cellH, drawW, drawH);
    ctx.drawImage(tileImg, half - pW, cellH, drawW, drawH);
    ctx.drawImage(tileImg, half + pW, cellH, drawW, drawH);
  } else {
    ctx.drawImage(tileImg, 0, 0, drawW, drawH);
  }
  return { data: ctx.getImageData(0,0,pW,pH).data, width: pW, height: pH, groutRGB: parseHexColor(settings.groutColor), cellW, cellH, drawW, drawH };
}

// ── Surface colors for overlay ──────────────────────────────────────────────

const SURFACE_COLORS: Record<string, [number,number,number]> = {
  floor:   [59,  130, 246],
  wall:    [34,  197, 94],
  ceiling: [168, 85,  247],
};

function surfaceColor(name: string) {
  return SURFACE_COLORS[name] ?? [255, 165, 0];
}

// ── Main component ──────────────────────────────────────────────────────────

interface Props {
  room: Room2DOption;
  onBack: () => void;
}

export default function Room2DViewer({ room, onBack }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [selectedSurface, setSelectedSurface] = useState<string | null>(null);
  const [tileSettings, setTileSettings] = useState<TileSettings>(DEFAULT_TILE_SETTINGS);
  const [selectedMaterial, setSelectedMaterial] = useState<MaterialInfo | null>(null);
  const [loading, setLoading] = useState(false);

  // Runtime data refs (avoid re-renders for large pixel data)
  const roomImgRef   = useRef<HTMLImageElement | null>(null);
  const maskDataRef  = useRef<Map<string, ImageData>>(new Map());
  const tileImgsRef      = useRef<Map<string, HTMLImageElement>>(new Map());
  const appliedRef       = useRef<Map<string, string>>(new Map());
  const roughnessRef     = useRef<Map<string, number>>(new Map());  // surface → roughness
  const [version, setVersion] = useState(0);
  const bump = useCallback(() => setVersion(v => v + 1), []);

  // ── Load room image + all masks on mount ──────────────────────────────────
  useEffect(() => {
    setLoading(true);
    maskDataRef.current.clear();
    appliedRef.current.clear();
    setSelectedSurface(null);
    setSelectedMaterial(null);

    const loadAll = async () => {
      const img = await loadImage(room.image_url);
      roomImgRef.current = img;

      await Promise.all(room.surfaces.map(async (s) => {
        const maskImg = await loadImage(s.mask_url);
        const c = document.createElement('canvas');
        c.width = img.naturalWidth; c.height = img.naturalHeight;
        const ctx = c.getContext('2d')!;
        ctx.drawImage(maskImg, 0, 0, img.naturalWidth, img.naturalHeight);
        maskDataRef.current.set(s.name, ctx.getImageData(0, 0, img.naturalWidth, img.naturalHeight));
      }));

      setLoading(false);
      bump();
    };
    loadAll().catch(console.error);
  }, [room, bump]);

  // ── Render canvas ─────────────────────────────────────────────────────────
  useEffect(() => {
    const canvas = canvasRef.current;
    const img = roomImgRef.current;
    if (!canvas || !img || loading) return;

    const W = img.naturalWidth, H = img.naturalHeight;
    canvas.width = W; canvas.height = H;
    const ctx = canvas.getContext('2d')!;

    // 1. Draw base image
    ctx.drawImage(img, 0, 0);
    const basePixels = ctx.getImageData(0, 0, W, H);

    // 2. For each surface: apply texture or colored overlay
    for (const surface of room.surfaces) {
      const maskData = maskDataRef.current.get(surface.name);
      if (!maskData) continue;
      const matId = appliedRef.current.get(surface.name);
      const tileImg = matId ? tileImgsRef.current.get(matId) : null;
      const isSelected = selectedSurface === surface.name;
      const [cr, cg, cb] = surfaceColor(surface.name);

      if (tileImg && matId) {
        const roughness = roughnessRef.current.get(surface.name) ?? 0.5;
        applyTile(basePixels.data, maskData.data, tileImg, tileSettings, W, H, roughness);
      } else {
        // Colored overlay
        const alpha = isSelected ? 0.45 : 0.22;
        overlayColor(basePixels.data, maskData.data, cr, cg, cb, alpha, W, H);
      }

      // Selection border: brighten outline
      if (isSelected) {
        outlineMask(ctx, maskData, W, H, cr, cg, cb);
      }
    }

    ctx.putImageData(basePixels, 0, 0);

    // 3. Re-draw selection outlines on top (putImageData clears compositing)
    for (const surface of room.surfaces) {
      const maskData = maskDataRef.current.get(surface.name);
      if (!maskData || selectedSurface !== surface.name) continue;
      const [cr, cg, cb] = surfaceColor(surface.name);
      outlineMask(ctx, maskData, W, H, cr, cg, cb);
    }
  }, [version, loading, selectedSurface, tileSettings, room.surfaces]);

  // ── Canvas click → detect which surface was clicked ──────────────────────
  const handleCanvasClick = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const img = roomImgRef.current;
    if (!canvas || !img) return;

    const rect = canvas.getBoundingClientRect();
    const scaleX = img.naturalWidth  / rect.width;
    const scaleY = img.naturalHeight / rect.height;
    const px = Math.round((e.clientX - rect.left) * scaleX);
    const py = Math.round((e.clientY - rect.top)  * scaleY);

    for (const surface of room.surfaces) {
      const maskData = maskDataRef.current.get(surface.name);
      if (!maskData) continue;
      const idx = (py * img.naturalWidth + px) * 4;
      if (maskData.data[idx] > 128) {
        setSelectedSurface(surface.name);
        return;
      }
    }
    setSelectedSurface(null);
  }, [room.surfaces]);

  // ── Material selected ─────────────────────────────────────────────────────
  const handleMaterialSelect = useCallback(async (mat: MaterialInfo) => {
    if (!selectedSurface) return;
    setSelectedMaterial(mat);
    setLoading(true);
    if (!tileImgsRef.current.has(mat.id)) {
      const img = await loadImage(mat.texture_url);
      tileImgsRef.current.set(mat.id, img);
    }
    appliedRef.current.set(selectedSurface, mat.id);
    roughnessRef.current.set(selectedSurface, mat.roughness ?? 0.5);
    setLoading(false);
    bump();
  }, [selectedSurface, bump]);

  const handleClearSurface = useCallback((name: string) => {
    appliedRef.current.delete(name);
    bump();
  }, [bump]);

  // Surface entries for sidebar
  const surfaceEntries: SurfaceEntry[] = room.surfaces.map(s => {
    const matId = appliedRef.current.get(s.name);
    const matImg = matId ? tileImgsRef.current.get(matId) : undefined;
    return {
      name: s.name,
      label: s.label,
      appliedMaterialId: matId ?? null,
      appliedMaterialName: selectedMaterial?.id === matId ? selectedMaterial?.name : undefined,
      appliedMaterialUrl: matImg ? matImg.src : undefined,
    };
  });

  const hasApplied = room.surfaces.some(s => appliedRef.current.has(s.name));
  const [compareActive, setCompareActive] = useState(false);

  return (
    <ViewerLayout
      roomLabel={room.label}
      onBack={onBack}
      isLoading={loading}
      surfaces={surfaceEntries}
      selectedSurface={selectedSurface}
      onSelectSurface={name => { setSelectedSurface(name); }}
      onClearSurface={handleClearSurface}
      selectedMaterial={selectedMaterial}
      tileSettings={tileSettings}
      onSelectMaterial={handleMaterialSelect}
      onSettingsChange={setTileSettings}
      compareAvailable={hasApplied}
      compareActive={compareActive}
      onToggleCompare={() => setCompareActive(v => !v)}
    >
      {compareActive ? (
        <CompareView
          originalUrl={roomImgRef.current?.src ?? null}
          compositeCanvas={canvasRef.current}
        />
      ) : (
        <div
          ref={containerRef}
          className="w-full h-full flex items-center justify-center bg-zinc-950 p-4"
        >
          {loading && !roomImgRef.current ? (
            <div className="flex items-center gap-2 text-zinc-500 text-sm">
              <svg className="animate-spin" width="16" height="16" viewBox="0 0 16 16" fill="none">
                <circle cx="8" cy="8" r="7" stroke="currentColor" strokeWidth="1.5" strokeDasharray="12 12" strokeLinecap="round"/>
              </svg>
              Loading room…
            </div>
          ) : (
            <canvas
              ref={canvasRef}
              onClick={handleCanvasClick}
              className="max-w-full max-h-full object-contain rounded-xl cursor-crosshair shadow-2xl"
            />
          )}
        </div>
      )}
    </ViewerLayout>
  );
}

// ── Pixel helpers ────────────────────────────────────────────────────────────

function overlayColor(
  pixels: Uint8ClampedArray,
  mask: Uint8ClampedArray,
  cr: number, cg: number, cb: number,
  alpha: number,
  W: number, H: number,
) {
  for (let i = 0; i < W * H * 4; i += 4) {
    if (mask[i] < 128) continue;
    pixels[i]   = Math.round(pixels[i]   * (1 - alpha) + cr * alpha);
    pixels[i+1] = Math.round(pixels[i+1] * (1 - alpha) + cg * alpha);
    pixels[i+2] = Math.round(pixels[i+2] * (1 - alpha) + cb * alpha);
  }
}

function applyTile(
  pixels: Uint8ClampedArray,
  mask: Uint8ClampedArray,
  tileImg: HTMLImageElement,
  settings: TileSettings,
  W: number, H: number,
  roughness = 0.5,
) {
  const pat = buildTilePattern(tileImg, settings);
  const { data: pd, width: pW, height: pH, groutRGB: [gR, gG, gB], cellW, cellH, drawW, drawH } = pat;

  // PBR parameter tables (same logic as PanoramaViewer.paintSurface)
  const shadeLo = roughness < 0.25 ? 0.08 : roughness < 0.65 ? 0.15 : 0.28;
  const shadeHi = roughness < 0.25 ? 4.0  : roughness < 0.65 ? 2.8  : 1.85;
  const specTF   = roughness < 0.25 ? 1.35 : roughness < 0.65 ? 1.65 : 99;
  const specMax  = roughness < 0.25 ? 0.90 : roughness < 0.65 ? 0.55 : 0.0;
  const cast     = roughness < 0.25 ? 0.18 : roughness < 0.65 ? 0.12 : 0.06;
  const microAmp = roughness < 0.25 ? 0.03 : roughness < 0.65 ? 0.06 : 0.09;
  const groutDk  = roughness < 0.25 ? 0.78 : roughness < 0.65 ? 0.70 : 0.60;
  const bevelFr  = roughness < 0.25 ? 0.07 : roughness < 0.65 ? 0.10 : 0.14;
  const bevelW   = drawW * bevelFr;

  // Pass 1: statistics
  let sumL = 0, n = 0;
  let bR = 0, bG = 0, bB = 0, bN = 0;
  const STRIDE = Math.max(1, Math.floor(W * H / 2000));
  for (let i = 0; i < W * H * 4; i += 4 * STRIDE) {
    if (mask[i] < 128) continue;
    const r = pixels[i], g = pixels[i+1], b = pixels[i+2];
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sumL += l; n++;
    if (l > 180) { bR += r; bG += g; bB += b; bN++; }
  }
  const meanL = Math.max(1, n > 0 ? sumL / n : 128);
  let castR = 1, castG = 1, castB = 1;
  if (bN > 3) {
    const bM = (bR + bG + bB) / (3 * bN);
    if (bM > 1) { castR = (bR/bN)/bM; castG = (bG/bN)/bM; castB = (bB/bN)/bM; }
  }

  // Pass 2: paint
  const tileWPx = settings.widthMm * (W / 500);
  const tileHPx = settings.heightMm * (H / 350);

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      if (mask[i] < 128) continue;

      const oR = pixels[i], oG = pixels[i+1], oB = pixels[i+2];
      const oL = 0.2126 * oR + 0.7152 * oG + 0.0722 * oB;

      const uFull = ((x / tileWPx) % 1 + 1) % 1;
      const vFull = ((y / tileHPx) % 1 + 1) % 1;
      const srcX = Math.min(Math.floor(uFull * pW), pW - 1);
      const srcY = Math.min(Math.floor(vFull * pH), pH - 1);
      const si = (srcY * pW + srcX) * 4;
      const tR = pd[si], tG = pd[si+1], tB = pd[si+2];

      // Grout
      const cDist = Math.abs(tR - gR) + Math.abs(tG - gG) + Math.abs(tB - gB);
      const isGrout = cDist < 28;
      const groutMul = isGrout ? groutDk : 1.0;

      // Bevel
      let bevel = 1.0;
      if (!isGrout) {
        const uCell = (uFull * pW) % cellW;
        const vCell = (vFull * pH) % cellH;
        const edgeDist = Math.min(uCell, drawW - uCell, vCell, drawH - vCell);
        if (edgeDist < bevelW) {
          const dark = roughness < 0.25 ? 0.88 : roughness < 0.65 ? 0.82 : 0.74;
          bevel = dark + (1 - dark) * (edgeDist / bevelW);
        }
      }

      // Micro-variation
      const tidX = Math.floor(x / tileWPx + 10000);
      const tidY = Math.floor(y / tileHPx + 10000);
      const hv = Math.sin(tidX * 127.1 + tidY * 311.7) * 43758.5453;
      const micro = 1.0 - microAmp / 2 + microAmp * (hv - Math.floor(hv));

      // Shading + specular
      const shade = Math.max(shadeLo, Math.min(shadeHi, oL / meanL));
      const maxC = Math.max(oR, oG, oB), sat = maxC - Math.min(oR, oG, oB);
      const spec = specMax > 0 && oL > meanL * specTF && sat < 50
        ? Math.min(specMax, (oL - meanL * specTF) / (meanL * 0.7) * specMax) : 0;

      const mul = shade * micro * bevel * groutMul;
      const baseR = tR * mul * (1 - cast + cast * castR);
      const baseG = tG * mul * (1 - cast + cast * castG);
      const baseB = tB * mul * (1 - cast + cast * castB);

      const outR = baseR + (oR - baseR) * spec;
      const outG = baseG + (oG - baseG) * spec;
      const outB = baseB + (oB - baseB) * spec;

      pixels[i]   = outR < 0 ? 0 : outR > 255 ? 255 : outR;
      pixels[i+1] = outG < 0 ? 0 : outG > 255 ? 255 : outG;
      pixels[i+2] = outB < 0 ? 0 : outB > 255 ? 255 : outB;
    }
  }
}

function outlineMask(
  ctx: CanvasRenderingContext2D,
  maskData: ImageData,
  W: number, H: number,
  cr: number, cg: number, cb: number,
) {
  // Find outline pixels (mask pixel with at least one non-mask neighbor)
  const tmpCanvas = document.createElement('canvas');
  tmpCanvas.width = W; tmpCanvas.height = H;
  const tmpCtx = tmpCanvas.getContext('2d')!;
  const outlineImg = tmpCtx.createImageData(W, H);
  const md = maskData.data;
  for (let y = 1; y < H - 1; y++) {
    for (let x = 1; x < W - 1; x++) {
      const i = (y * W + x) * 4;
      if (md[i] < 128) continue;
      const hasEdge =
        md[((y-1)*W+x)*4] < 128 || md[((y+1)*W+x)*4] < 128 ||
        md[(y*W+x-1)*4]   < 128 || md[(y*W+x+1)*4]   < 128;
      if (!hasEdge) continue;
      outlineImg.data[i]   = cr;
      outlineImg.data[i+1] = cg;
      outlineImg.data[i+2] = cb;
      outlineImg.data[i+3] = 255;
    }
  }
  tmpCtx.putImageData(outlineImg, 0, 0);
  ctx.drawImage(tmpCanvas, 0, 0);
}
