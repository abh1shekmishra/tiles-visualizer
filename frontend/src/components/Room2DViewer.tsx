import { useCallback, useEffect, useRef, useState } from 'react';
import type { Room2DOption } from '../hooks/useApi';
import { loadImage } from '../hooks/useApi';
import type { MaterialInfo, TileSettings } from '../types';
import { DEFAULT_TILE_SETTINGS } from '../types';
import ViewerLayout from './ViewerLayout';
import CompareView from './CompareView';
import type { SurfaceEntry } from './SurfacePanel';
import { buildTileAtlas } from '../lib/tilePatterns';
import { computeAOMap, aoFactor } from '../lib/ao';

const AO_RADIUS = 14;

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

  // Interactive SAM2 click-refinement state.
  const [refineMode, setRefineMode] = useState(false);
  const [posClicks, setPosClicks] = useState<[number, number][]>([]);
  const [negClicks, setNegClicks] = useState<[number, number][]>([]);
  const [refining, setRefining] = useState(false);

  // Runtime data refs (avoid re-renders for large pixel data)
  const roomImgRef   = useRef<HTMLImageElement | null>(null);
  const maskDataRef  = useRef<Map<string, ImageData>>(new Map());
  /** Per-surface AO (corner darkening) precomputed from each mask. */
  const aoMapsRef = useRef<Map<string, Uint8Array>>(new Map());
  /** Depth map at native room resolution — uint8 single channel in alpha pos.
   *  255 = closest to camera; 0 = furthest. Used for tile size scaling. */
  const depthDataRef = useRef<Uint8Array | null>(null);
  const tileImgsRef      = useRef<Map<string, HTMLImageElement>>(new Map());
  const appliedRef       = useRef<Map<string, string>>(new Map());
  const roughnessRef     = useRef<Map<string, number>>(new Map());  // surface → roughness
  const [version, setVersion] = useState(0);
  const bump = useCallback(() => setVersion(v => v + 1), []);

  // ── Load room image + all masks on mount ──────────────────────────────────
  useEffect(() => {
    setLoading(true);
    maskDataRef.current.clear();
    aoMapsRef.current.clear();
    appliedRef.current.clear();
    depthDataRef.current = null;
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
        const imgData = ctx.getImageData(0, 0, img.naturalWidth, img.naturalHeight);
        maskDataRef.current.set(s.name, imgData);
      }));

      // Arbitrate overlapping masks: for any pixel claimed by multiple
      // surfaces (e.g., at the floor/wall seam, both VitMatte alphas may
      // be > 0), the highest-alpha surface wins. Losers get alpha=0. This
      // prevents "double painting" where two surface tiles bleed together
      // at the corner.
      const W = img.naturalWidth, H = img.naturalHeight;
      const names = room.surfaces.map(s => s.name);
      const datas = names.map(n => maskDataRef.current.get(n)!.data);
      for (let i = 0; i < W * H * 4; i += 4) {
        let maxA = 0, winner = -1;
        for (let s = 0; s < datas.length; s++) {
          const a = datas[s][i];
          if (a > maxA) { maxA = a; winner = s; }
        }
        for (let s = 0; s < datas.length; s++) {
          if (s !== winner) datas[s][i] = 0;
        }
      }

      // Now compute AO per surface from the ARBITRATED mask.
      for (const s of room.surfaces) {
        const data = maskDataRef.current.get(s.name)!.data;
        aoMapsRef.current.set(
          s.name,
          computeAOMap(data, W, H, AO_RADIUS),
        );
      }

      // Optional depth map for depth-aware tile scaling.
      if (room.depth_url) {
        try {
          const depthImg = await loadImage(room.depth_url);
          const dc = document.createElement('canvas');
          dc.width = img.naturalWidth; dc.height = img.naturalHeight;
          const dctx = dc.getContext('2d')!;
          dctx.drawImage(depthImg, 0, 0, img.naturalWidth, img.naturalHeight);
          const rgba = dctx.getImageData(0, 0, img.naturalWidth, img.naturalHeight).data;
          // Extract single channel (depth is greyscale, R==G==B)
          const single = new Uint8Array(img.naturalWidth * img.naturalHeight);
          for (let i = 0, j = 0; i < rgba.length; i += 4, j++) single[j] = rgba[i];
          depthDataRef.current = single;
        } catch {
          depthDataRef.current = null;
        }
      }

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
        applyTile(
          basePixels.data,
          maskData.data,
          tileImg,
          tileSettings,
          W, H,
          roughness,
          depthDataRef.current,
          aoMapsRef.current.get(surface.name) ?? null,
        );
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

    // 4. Refine-mode click markers
    if (refineMode) {
      const r = Math.max(6, Math.round(W / 180));
      for (const [x, y] of posClicks) {
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(34, 197, 94, 0.85)';
        ctx.fill();
        ctx.strokeStyle = 'white'; ctx.lineWidth = Math.max(1, r / 3); ctx.stroke();
      }
      for (const [x, y] of negClicks) {
        ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fillStyle = 'rgba(239, 68, 68, 0.85)';
        ctx.fill();
        ctx.strokeStyle = 'white'; ctx.lineWidth = Math.max(1, r / 3); ctx.stroke();
      }
    }
  }, [version, loading, selectedSurface, tileSettings, room.surfaces, refineMode, posClicks, negClicks]);

  // ── Canvas click → detect which surface was clicked (or place refine point) ─
  const handleCanvasClick = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    const img = roomImgRef.current;
    if (!canvas || !img) return;

    const rect = canvas.getBoundingClientRect();
    const scaleX = img.naturalWidth  / rect.width;
    const scaleY = img.naturalHeight / rect.height;
    const px = Math.round((e.clientX - rect.left) * scaleX);
    const py = Math.round((e.clientY - rect.top)  * scaleY);

    // Refine mode: collect positive (left-click) or negative (shift / right-click) points
    if (refineMode && selectedSurface) {
      const isNeg = e.shiftKey || e.button === 2 || (e as any).ctrlKey;
      if (isNeg) {
        setNegClicks(prev => [...prev, [px, py]]);
      } else {
        setPosClicks(prev => [...prev, [px, py]]);
      }
      return;
    }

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
  }, [room.surfaces, refineMode, selectedSurface]);

  // Right-click suppression while refining (so it doesn't open browser menu)
  const handleContextMenu = useCallback((e: React.MouseEvent<HTMLCanvasElement>) => {
    if (refineMode) {
      e.preventDefault();
      handleCanvasClick(e);
    }
  }, [refineMode, handleCanvasClick]);

  // ── Refine mask via SAM2 click prompts ───────────────────────────────────
  const applyRefinement = useCallback(async () => {
    if (!selectedSurface) return;
    if (posClicks.length === 0 && negClicks.length === 0) return;
    setRefining(true);
    try {
      const res = await fetch('/api/segments/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          target_kind: 'room2d',
          target_id: room.id,
          surface_name: selectedSurface,
          positive_points: posClicks,
          negative_points: negClicks,
        }),
      });
      if (!res.ok) throw new Error(`refine failed: ${res.status}`);
      const data = await res.json();

      // Reload just this surface's mask data (cache-busted URL).
      const newImg = await loadImage(data.mask_url);
      const img = roomImgRef.current!;
      const c = document.createElement('canvas');
      c.width = img.naturalWidth; c.height = img.naturalHeight;
      const ctx = c.getContext('2d')!;
      ctx.drawImage(newImg, 0, 0, img.naturalWidth, img.naturalHeight);
      const newData = ctx.getImageData(0, 0, img.naturalWidth, img.naturalHeight);
      maskDataRef.current.set(selectedSurface, newData);

      // Re-arbitrate against the other surfaces (the refined surface may
      // now overlap with neighbors at different pixels).
      const W = img.naturalWidth, H = img.naturalHeight;
      const datas = room.surfaces.map(s => maskDataRef.current.get(s.name)!.data);
      for (let i = 0; i < W * H * 4; i += 4) {
        let maxA = 0, winner = -1;
        for (let s = 0; s < datas.length; s++) {
          const a = datas[s][i];
          if (a > maxA) { maxA = a; winner = s; }
        }
        for (let s = 0; s < datas.length; s++) {
          if (s !== winner) datas[s][i] = 0;
        }
      }
      // Re-compute AO for the changed surface.
      aoMapsRef.current.set(
        selectedSurface,
        computeAOMap(maskDataRef.current.get(selectedSurface)!.data, W, H, AO_RADIUS),
      );

      setPosClicks([]);
      setNegClicks([]);
      bump();
    } catch (err) {
      console.error(err);
    } finally {
      setRefining(false);
    }
  }, [selectedSurface, posClicks, negClicks, room.id, room.surfaces, bump]);

  const clearClicks = useCallback(() => {
    setPosClicks([]);
    setNegClicks([]);
  }, []);

  const toggleRefineMode = useCallback(() => {
    setRefineMode(m => !m);
    setPosClicks([]);
    setNegClicks([]);
  }, []);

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
            <div className="relative max-w-full max-h-full">
              <canvas
                ref={canvasRef}
                onClick={handleCanvasClick}
                onContextMenu={handleContextMenu}
                className="max-w-full max-h-full object-contain rounded-xl cursor-crosshair shadow-2xl"
              />
              {/* Refine-mode floating control panel */}
              {selectedSurface && (
                <div className="absolute top-3 right-3 flex flex-col gap-1.5 z-10">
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
                        Click = add to mask
                        <br />
                        Shift+click / right-click = remove
                      </div>
                      <div className="flex gap-3 text-[11px]">
                        <span className="flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full bg-green-500"/>{posClicks.length}
                        </span>
                        <span className="flex items-center gap-1">
                          <span className="w-2 h-2 rounded-full bg-red-500"/>{negClicks.length}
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
  depth: Uint8Array | null = null,
  ao: Uint8Array | null = null,
) {
  const pat = buildTileAtlas(tileImg, settings);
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

  // Pass 1: statistics + dominant light center-of-mass
  let sumL = 0, n = 0;
  let bR = 0, bG = 0, bB = 0, bN = 0;
  let bSumX = 0, bSumY = 0;       // bright-pixel center-of-mass → light direction
  const STRIDE = Math.max(1, Math.floor(W * H / 2000));
  for (let i = 0; i < W * H * 4; i += 4 * STRIDE) {
    if (mask[i] < 128) continue;
    const r = pixels[i], g = pixels[i+1], b = pixels[i+2];
    const l = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    sumL += l; n++;
    if (l > 180) {
      bR += r; bG += g; bB += b; bN++;
      const px = (i >> 2) % W;
      const py = (i >> 2) / W | 0;
      bSumX += px; bSumY += py;
    }
  }
  const meanL = Math.max(1, n > 0 ? sumL / n : 128);
  let castR = 1, castG = 1, castB = 1;
  if (bN > 3) {
    const bM = (bR + bG + bB) / (3 * bN);
    if (bM > 1) { castR = (bR/bN)/bM; castG = (bG/bN)/bM; castB = (bB/bN)/bM; }
  }
  // Normalize light center into [0,1] image coords; fallback to upper-center.
  const lightCX = bN > 0 ? (bSumX / bN) / W : 0.5;
  const lightCY = bN > 0 ? (bSumY / bN) / H : 0.3;

  // Pass 2: paint
  const tileWPx = settings.widthMm * (W / 500);
  const tileHPx = settings.heightMm * (H / 350);

  // Depth-aware tile scaling: tiles further from camera render smaller.
  // We accumulate UV along each row (for u) and column (for v) so that the
  // per-pixel UV step is 1 / (basePx * depthScale). This gives continuous
  // tile boundaries within each row/column. Works well for room interiors
  // where depth varies primarily along one axis per surface.
  //
  // Scale function: depth=1 (closest) → 1.6× larger tiles; depth=0 (furthest)
  // → 0.35× smaller. The mid-depth pixel keeps approximately the original
  // pixel rate so existing tunings remain valid.
  const depthMin = 0.35;
  const depthMax = 1.6;
  let uMap: Float32Array | null = null;
  let vMap: Float32Array | null = null;
  if (depth) {
    uMap = new Float32Array(W * H);
    vMap = new Float32Array(W * H);
    for (let y = 0; y < H; y++) {
      let u = 0;
      const rowBase = y * W;
      for (let x = 0; x < W; x++) {
        const idx = rowBase + x;
        const d = depth[idx] / 255;
        const dScale = depthMin + (depthMax - depthMin) * d;
        u += 1 / (tileWPx * dScale);
        uMap[idx] = u;
      }
    }
    for (let x = 0; x < W; x++) {
      let v = 0;
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        const d = depth[idx] / 255;
        const dScale = depthMin + (depthMax - depthMin) * d;
        v += 1 / (tileHPx * dScale);
        vMap[idx] = v;
      }
    }
  }

  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = (y * W + x) * 4;
      const maskAlpha = mask[i];
      if (maskAlpha < 8) continue;   // fully background

      const oR = pixels[i], oG = pixels[i+1], oB = pixels[i+2];
      const oL = 0.2126 * oR + 0.7152 * oG + 0.0722 * oB;

      const pidx = y * W + x;
      const uRaw = uMap ? uMap[pidx] : x / tileWPx;
      const vRaw = vMap ? vMap[pidx] : y / tileHPx;
      const uFull = ((uRaw % 1) + 1) % 1;
      const vFull = ((vRaw % 1) + 1) % 1;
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

      // Micro-variation — keyed off the UV tile cell so each tile gets a
      // stable random shade regardless of depth scaling.
      const tidX = Math.floor(uRaw + 10000);
      const tidY = Math.floor(vRaw + 10000);
      const hv = Math.sin(tidX * 127.1 + tidY * 311.7) * 43758.5453;
      const micro = 1.0 - microAmp / 2 + microAmp * (hv - Math.floor(hv));

      // Shading + specular
      const shade = Math.max(shadeLo, Math.min(shadeHi, oL / meanL));
      const maxC = Math.max(oR, oG, oB), sat = maxC - Math.min(oR, oG, oB);
      const spec = specMax > 0 && oL > meanL * specTF && sat < 50
        ? Math.min(specMax, (oL - meanL * specTF) / (meanL * 0.7) * specMax) : 0;

      // Directional highlight from the photo's dominant bright region —
      // gives glossy tiles a subtle bias toward the light source so the
      // synthesized surface picks up the same lighting direction as the photo.
      let directional = 1.0;
      if (roughness < 0.4) {
        const ddx = x / W - lightCX;
        const ddy = y / H - lightCY;
        const dist2 = ddx * ddx + ddy * ddy;
        directional = 1.0 + (roughness < 0.25 ? 0.18 : 0.10) * Math.exp(-dist2 * 6);
      }

      // Corner AO: darken tile pixels near surface boundaries (the "contact
      // shadow" you see where floor meets wall, etc.). Skip for glossy
      // tiles where it reads as dirt instead of shadow.
      const aoF = ao && roughness > 0.2
        ? aoFactor(ao, pidx, AO_RADIUS, roughness > 0.65 ? 0.55 : 0.70)
        : 1.0;

      const mul = shade * micro * bevel * groutMul * aoF * directional;
      const baseR = tR * mul * (1 - cast + cast * castR);
      const baseG = tG * mul * (1 - cast + cast * castG);
      const baseB = tB * mul * (1 - cast + cast * castB);

      const outR = baseR + (oR - baseR) * spec;
      const outG = baseG + (oG - baseG) * spec;
      const outB = baseB + (oB - baseB) * spec;

      // Soft-blend tile vs original by ViTMatte alpha — feathers boundaries
      // at carpets, baseboards, fabric, plants. Pure 1.0 inside, smooth
      // falloff toward 0 outside.
      const alpha = maskAlpha / 255;
      const finalR = outR * alpha + oR * (1 - alpha);
      const finalG = outG * alpha + oG * (1 - alpha);
      const finalB = outB * alpha + oB * (1 - alpha);

      pixels[i]   = finalR < 0 ? 0 : finalR > 255 ? 255 : finalR;
      pixels[i+1] = finalG < 0 ? 0 : finalG > 255 ? 255 : finalG;
      pixels[i+2] = finalB < 0 ? 0 : finalB > 255 ? 255 : finalB;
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
