import type { MaterialInfo, CostEstimate } from '../types';

const BASE = '';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(BASE + url, init);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`API ${res.status}: ${text}`);
  }
  return res.json();
}

// ── Pre-generated options ────────────────────────────────────────────────────

export interface PreSurface {
  name: string;
  label: string;
  mask_url: string;
}

export interface PanoramaOption {
  id: string;
  label: string;
  image_url: string;
  thumbnail_url: string;
  surfaces: PreSurface[];
  layout: {
    width_m: number;
    depth_m: number;
    height_m: number;
    camera_height_m: number;
    floor_polygon_m: number[][];
    rotation_rad: number;
    num_walls: number;
  };
}

export interface Room2DOption {
  id: string;
  label: string;
  image_url: string;
  thumbnail_url: string;
  surfaces: PreSurface[];
  /** Optional depth map (uint8 PNG, 255=closest). Enables depth-aware
   *  tile scaling so distant tiles render smaller. */
  depth_url?: string;
}

export async function getPanoramas(): Promise<PanoramaOption[]> {
  const d = await fetchJson<{ panoramas: PanoramaOption[] }>('/api/options/panoramas');
  return d.panoramas;
}

export async function getRooms2d(): Promise<Room2DOption[]> {
  const d = await fetchJson<{ rooms: Room2DOption[] }>('/api/options/rooms2d');
  return d.rooms;
}

// ── Materials ────────────────────────────────────────────────────────────────

export async function listMaterials(): Promise<MaterialInfo[]> {
  const data = await fetchJson<{ materials: MaterialInfo[] }>('/api/materials');
  return data.materials;
}

// ── Cost estimation ──────────────────────────────────────────────────────────

export async function calculateCost(params: {
  area_sqm: number;
  tile_width_mm: number;
  tile_height_mm: number;
  tiles_per_box: number;
  price_per_box: number;
  waste_factor?: number;
}): Promise<CostEstimate> {
  return fetchJson('/api/estimate/cost', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
}

// ── Image helpers ────────────────────────────────────────────────────────────

export function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}
