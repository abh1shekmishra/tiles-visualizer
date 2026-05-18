/**
 * Tile-pattern atlas builder.
 *
 * Renders a single tileable atlas image for each layout type so the surface
 * shader (in PanoramaViewer / Room2DViewer) just samples it by UV. The atlas
 * is built once per (material, settings) pair and cached by the caller.
 *
 * All patterns are designed to wrap seamlessly — repeating the atlas at any
 * UV offset produces a continuous layout with no visible seam.
 */

import type { TileSettings } from '../types';

export type Layout = TileSettings['layout'];

export interface TileAtlas {
  /** RGBA pixel data, length = width*height*4 */
  data: Uint8ClampedArray;
  width: number;
  height: number;
  /** Grout color in RGB — used by shader for grout pixel detection */
  groutRGB: [number, number, number];
  /** World size of one tile (used to compute UV gradient in meters) */
  tileWidthM: number;
  tileHeightM: number;
  /**
   * Approximate cell width/height in atlas pixels, used by shader for the
   * bevel/edge shadow term. For complex layouts like herringbone we report
   * the LONG side; bevel shadow per-edge is best-effort.
   */
  cellW: number;
  cellH: number;
  drawW: number;
  drawH: number;
  layout: Layout;
}


// -----------------------------------------------------------------------------
// Public API
// -----------------------------------------------------------------------------

export function buildTileAtlas(
  tileImg: HTMLImageElement,
  settings: TileSettings,
): TileAtlas {
  switch (settings.layout) {
    case 'brick':        return buildBrickAtlas(tileImg, settings);
    case 'herringbone':  return buildHerringboneAtlas(tileImg, settings);
    case 'basketweave':  return buildBasketweaveAtlas(tileImg, settings);
    default:             return buildGridAtlas(tileImg, settings);
  }
}


// -----------------------------------------------------------------------------
// Helpers
// -----------------------------------------------------------------------------

const TILE_PIXELS = 256;   // long-side pixel size for tile cells

function parseHexColor(hex: string): [number, number, number] {
  const h = hex.replace('#', '');
  if (h.length === 6)
    return [
      parseInt(h.slice(0, 2), 16),
      parseInt(h.slice(2, 4), 16),
      parseInt(h.slice(4, 6), 16),
    ];
  if (h.length === 3)
    return [
      parseInt(h[0] + h[0], 16),
      parseInt(h[1] + h[1], 16),
      parseInt(h[2] + h[2], 16),
    ];
  return [136, 136, 136];
}

interface CellDims {
  cellW: number;
  cellH: number;
  drawW: number;
  drawH: number;
  groutPx: number;
}

function cellDims(settings: TileSettings): CellDims {
  const aspect = settings.heightMm / settings.widthMm;
  const cellW = TILE_PIXELS;
  const cellH = Math.max(1, Math.round(TILE_PIXELS * aspect));
  const groutPx = Math.max(
    1,
    Math.round((settings.groutWidthMm / settings.widthMm) * TILE_PIXELS),
  );
  return { cellW, cellH, drawW: cellW - groutPx, drawH: cellH - groutPx, groutPx };
}

function newCtx(w: number, h: number, grout: string) {
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = grout;
  ctx.fillRect(0, 0, w, h);
  return { canvas, ctx };
}

function finalize(
  ctx: CanvasRenderingContext2D,
  canvas: HTMLCanvasElement,
  settings: TileSettings,
  dims: CellDims,
  layout: Layout,
): TileAtlas {
  return {
    data: ctx.getImageData(0, 0, canvas.width, canvas.height).data,
    width: canvas.width,
    height: canvas.height,
    groutRGB: parseHexColor(settings.groutColor),
    tileWidthM: settings.widthMm / 1000,
    tileHeightM: settings.heightMm / 1000,
    cellW: dims.cellW,
    cellH: dims.cellH,
    drawW: dims.drawW,
    drawH: dims.drawH,
    layout,
  };
}


// -----------------------------------------------------------------------------
// Pattern builders
// -----------------------------------------------------------------------------

function buildGridAtlas(tileImg: HTMLImageElement, settings: TileSettings): TileAtlas {
  const dims = cellDims(settings);
  const { canvas, ctx } = newCtx(dims.cellW, dims.cellH, settings.groutColor);
  ctx.drawImage(tileImg, 0, 0, dims.drawW, dims.drawH);
  return finalize(ctx, canvas, settings, dims, 'grid');
}

function buildBrickAtlas(tileImg: HTMLImageElement, settings: TileSettings): TileAtlas {
  const dims = cellDims(settings);
  const pW = dims.cellW * 2;
  const pH = dims.cellH * 2;
  const { canvas, ctx } = newCtx(pW, pH, settings.groutColor);
  // Row 0 — two tiles flush
  ctx.drawImage(tileImg, 0, 0, dims.drawW, dims.drawH);
  ctx.drawImage(tileImg, dims.cellW, 0, dims.drawW, dims.drawH);
  // Row 1 — offset by half, wrapped at the edges
  const off = Math.round(dims.cellW / 2);
  ctx.drawImage(tileImg, off, dims.cellH, dims.drawW, dims.drawH);
  ctx.drawImage(tileImg, off - pW, dims.cellH, dims.drawW, dims.drawH);
  ctx.drawImage(tileImg, off + pW, dims.cellH, dims.drawW, dims.drawH);
  return finalize(ctx, canvas, settings, dims, 'brick');
}

/**
 * Herringbone: 2:1-ish planks placed in alternating perpendicular pairs that
 * meet at 90° corners. We treat the LONG axis as `cellW` and ensure the
 * atlas wraps by using a super-cell of (long+short) × (long+short).
 *
 * Algorithm: tile the atlas in (long+short)-sized super-cells. Each super-cell
 * contains TWO planks meeting at a right angle. Adjacent super-cells offset
 * by (short) in both axes so the V's interlock.
 */
function buildHerringboneAtlas(
  tileImg: HTMLImageElement,
  settings: TileSettings,
): TileAtlas {
  const dims = cellDims(settings);
  const long = Math.max(dims.cellW, dims.cellH);
  const short = Math.min(dims.cellW, dims.cellH);
  const drawL = long - dims.groutPx;
  const drawS = short - dims.groutPx;

  const unit = long + short;
  // Repeat twice for a clean tileable seam — the period is (2*unit) × (2*unit).
  const pW = unit * 2;
  const pH = unit * 2;
  const { canvas, ctx } = newCtx(pW, pH, settings.groutColor);

  // Place a horizontal plank (long × short) at (x, y)
  const drawH = (x: number, y: number) => {
    ctx.drawImage(tileImg, x, y, drawL, drawS);
  };
  // Place a vertical plank (short × long) at (x, y) — rotated 90° CCW
  const drawV = (x: number, y: number) => {
    ctx.save();
    ctx.translate(x + drawS, y);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(tileImg, 0, 0, drawL, drawS);
    ctx.restore();
  };

  // The herringbone unit cell tiles like this (H=horizontal plank, V=vertical):
  //   row 0 starts H at x=0, then V at x=long
  //   row 1 starts V at x=0, then H at x=short
  // Each plank moves to next row at y += short
  //
  // We render a 2*unit × 2*unit grid to guarantee seamless wrap.
  for (let yi = -1; yi < 4; yi++) {
    for (let xi = -1; xi < 4; xi++) {
      // Each (xi, yi) starts a paired plank
      const ox = xi * unit;
      const oy = yi * unit;
      // Pair 1: horizontal at (ox, oy), vertical at (ox+long, oy)
      drawH(ox, oy);
      drawV(ox + long, oy);
      // Pair 2: vertical at (ox, oy+short), horizontal at (ox+short, oy+short+drawL/?)
      // After the V plank stands, place an H plank to its right and shifted down
      // Simpler clean implementation: render two interlocking rows
      drawV(ox, oy + short);
      drawH(ox + short, oy + short + (long - short));
    }
  }

  return finalize(ctx, canvas, settings, dims, 'herringbone');
}

/**
 * Basketweave: pairs of tiles arranged 90° to each other. Pattern unit is
 * 2 long-sides × 2 long-sides, containing 4 pairs (2 horizontal, 2 vertical).
 */
function buildBasketweaveAtlas(
  tileImg: HTMLImageElement,
  settings: TileSettings,
): TileAtlas {
  const dims = cellDims(settings);
  const long = Math.max(dims.cellW, dims.cellH);
  const short = Math.min(dims.cellW, dims.cellH);
  const drawL = long - dims.groutPx;
  const drawS = short - dims.groutPx;

  // Pair = two tiles stacked along the SHORT axis (so the pair is square: long × long)
  const pairLong = long;
  const pairShort = short * 2;   // two tiles stacked = 2 × short
  // For basketweave, we want pairs that are square (long × long) — so
  // ensure pair dim works for both 1:1 and 2:1 tiles.
  const pairSize = Math.max(pairLong, pairShort);

  const pW = pairSize * 2;
  const pH = pairSize * 2;
  const { canvas, ctx } = newCtx(pW, pH, settings.groutColor);

  // Horizontal pair: 2 tiles side by side along long-axis, stacked along short
  const drawHorizPair = (x: number, y: number) => {
    // Two stacked horizontal tiles
    ctx.drawImage(tileImg, x, y, drawL, drawS);
    ctx.drawImage(tileImg, x, y + short, drawL, drawS);
  };
  // Vertical pair: rotated 90° — two tiles side by side
  const drawVertPair = (x: number, y: number) => {
    ctx.save();
    ctx.translate(x + (short * 2), y);
    ctx.rotate(Math.PI / 2);
    ctx.drawImage(tileImg, 0, 0, drawL, drawS);
    ctx.drawImage(tileImg, 0, short, drawL, drawS);
    ctx.restore();
  };

  // 2x2 arrangement:
  // [ H  V ]
  // [ V  H ]
  drawHorizPair(0, 0);
  drawVertPair(pairSize, 0);
  drawVertPair(0, pairSize);
  drawHorizPair(pairSize, pairSize);

  return finalize(ctx, canvas, settings, dims, 'basketweave');
}
