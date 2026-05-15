import { useCallback, useRef, useState } from 'react';
import * as THREE from 'three';

import LandingPage from './pages/LandingPage';
import RoomSelector from './pages/RoomSelector';
import ViewerLayout from './components/ViewerLayout';
import PanoramaViewer from './components/PanoramaViewer';
import type { PanoSurface, SurfaceName } from './components/PanoramaViewer';
import Room2DViewer from './components/Room2DViewer';
import CompareView from './components/CompareView';

import type { PanoramaOption, Room2DOption } from './hooks/useApi';
import { loadImage } from './hooks/useApi';
import type { MaterialInfo, TileSettings } from './types';
import { DEFAULT_TILE_SETTINGS } from './types';
import type { SurfaceEntry } from './components/SurfacePanel';

type Mode = 'panorama' | 'room2d';
type AppState =
  | { view: 'landing' }
  | { view: 'select'; mode: Mode }
  | { view: 'pano';   pano: PanoramaOption }
  | { view: 'room2d'; room: Room2DOption };

export default function App() {
  const [state, setState] = useState<AppState>({ view: 'landing' });

  if (state.view === 'landing')
    return <LandingPage onSelect={m => setState({ view: 'select', mode: m })} />;

  if (state.view === 'select')
    return (
      <RoomSelector
        mode={state.mode}
        onSelect={item =>
          setState(
            state.mode === 'panorama'
              ? { view: 'pano',   pano: item as PanoramaOption }
              : { view: 'room2d', room: item as Room2DOption }
          )
        }
        onBack={() => setState({ view: 'landing' })}
      />
    );

  if (state.view === 'pano')
    return (
      <PanoViewerShell
        pano={state.pano}
        onBack={() => setState({ view: 'select', mode: 'panorama' })}
      />
    );

  if (state.view === 'room2d')
    return (
      <Room2DViewer
        room={state.room}
        onBack={() => setState({ view: 'select', mode: 'room2d' })}
      />
    );

  return null;
}

/* ── Panorama viewer shell ─────────────────────────────────────────────── */

function PanoViewerShell({ pano, onBack }: { pano: PanoramaOption; onBack: () => void }) {
  const [panoSurfaces, setPanoSurfaces] = useState<PanoSurface[]>(
    pano.surfaces.map(s => ({ name: s.name, label: s.label, maskUrl: s.mask_url, maskData: null, materialId: null }))
  );
  const [selectedSurface, setSelectedSurface] = useState<SurfaceName | null>(null);
  const [selectedMaterial, setSelectedMaterial] = useState<MaterialInfo | null>(null);
  const [tileSettings, setTileSettings] = useState<TileSettings>(DEFAULT_TILE_SETTINGS);
  const [loading, setLoading] = useState(false);
  const [compareActive, setCompareActive] = useState(false);

  const tileImagesRef = useRef<Map<string, HTMLImageElement>>(new Map());
  // Material catalog: id → {name, url}
  const matInfoRef = useRef<Map<string, { name: string; url: string }>>(new Map());
  // Composite canvas ref exposed by PanoramaViewer for compare mode
  const compositeCanvasRef = useRef<HTMLCanvasElement | null>(null);

  const hasApplied = panoSurfaces.some(s => s.materialId);

  const handleSelectSurface = useCallback((name: SurfaceName) => {
    setSelectedSurface(name);
  }, []);

  const handleSelectMaterial = useCallback(async (mat: MaterialInfo) => {
    setSelectedMaterial(mat);
    if (!selectedSurface) return;
    setLoading(true);
    try {
      if (!tileImagesRef.current.has(mat.id)) {
        tileImagesRef.current.set(mat.id, await loadImage(mat.texture_url));
      }
      matInfoRef.current.set(mat.id, { name: mat.name, url: mat.thumbnail_url });
      setPanoSurfaces(prev => prev.map(s =>
        s.name === selectedSurface ? { ...s, materialId: mat.id, roughness: mat.roughness } : s
      ));
    } finally {
      setLoading(false);
    }
  }, [selectedSurface]);

  const handleClearSurface = useCallback((name: SurfaceName) => {
    setPanoSurfaces(prev => prev.map(s => s.name === name ? { ...s, materialId: null } : s));
    if (selectedSurface === name) setSelectedSurface(null);
  }, [selectedSurface]);

  // Build surface entries for the sidebar
  const surfaceEntries: SurfaceEntry[] = panoSurfaces.map(s => {
    const info = s.materialId ? matInfoRef.current.get(s.materialId) : undefined;
    return {
      name: s.name,
      label: s.label,
      appliedMaterialId: s.materialId,
      appliedMaterialName: info?.name,
      appliedMaterialUrl: info?.url,
    };
  });

  const layout = pano.layout ? {
    floorPolygon: pano.layout.floor_polygon_m as [number, number][],
    roomHeightM:  pano.layout.height_m,
    cameraHeightM: pano.layout.camera_height_m,
  } : null;

  return (
    <ViewerLayout
      roomLabel={pano.label}
      onBack={onBack}
      isLoading={loading}
      surfaces={surfaceEntries}
      selectedSurface={selectedSurface}
      onSelectSurface={handleSelectSurface}
      onClearSurface={handleClearSurface}
      selectedMaterial={selectedMaterial}
      tileSettings={tileSettings}
      onSelectMaterial={handleSelectMaterial}
      onSettingsChange={setTileSettings}
      compareAvailable={hasApplied}
      compareActive={compareActive}
      onToggleCompare={() => setCompareActive(v => !v)}
    >
      {compareActive ? (
        <CompareView
          originalUrl={pano.image_url}
          compositeCanvas={compositeCanvasRef.current}
        />
      ) : (
        <PanoramaViewer
          panoramaUrl={pano.image_url}
          surfaces={panoSurfaces}
          tileImages={tileImagesRef.current}
          tileSettings={tileSettings}
          selectedSurface={selectedSurface}
          layout={layout}
          onCompositeCanvas={c => { compositeCanvasRef.current = c; }}
        />
      )}
    </ViewerLayout>
  );
}
