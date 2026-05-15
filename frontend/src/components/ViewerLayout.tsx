import { useState } from 'react';
import type { TileSettings, MaterialInfo } from '../types';
import SurfacePanel, { type SurfaceEntry } from './SurfacePanel';
import TileCatalog from './TileCatalog';
import TileControls from './TileControls';

type SideTab = 'surfaces' | 'tiles' | 'settings';

interface Props {
  // Header
  roomLabel: string;
  onBack: () => void;
  isLoading?: boolean;

  // Surfaces
  surfaces: SurfaceEntry[];
  selectedSurface: string | null;
  onSelectSurface: (name: string) => void;
  onClearSurface: (name: string) => void;

  // Tiles
  selectedMaterial: MaterialInfo | null;
  tileSettings: TileSettings;
  onSelectMaterial: (m: MaterialInfo) => void;
  onSettingsChange: (s: TileSettings) => void;

  // Compare
  compareAvailable?: boolean;
  compareActive?: boolean;
  onToggleCompare?: () => void;

  // Main content (room viewer)
  children: React.ReactNode;
}

export default function ViewerLayout({
  roomLabel, onBack, isLoading,
  surfaces, selectedSurface, onSelectSurface, onClearSurface,
  selectedMaterial, tileSettings, onSelectMaterial, onSettingsChange,
  compareAvailable, compareActive, onToggleCompare,
  children,
}: Props) {
  const [sideTab, setSideTab] = useState<SideTab>('surfaces');

  // Auto-switch to tiles tab when a surface is selected
  const handleSelectSurface = (name: string) => {
    onSelectSurface(name);
    setSideTab('tiles');
  };

  const surfaceHint = selectedSurface?.includes('floor') ? 'floor'
    : selectedSurface?.includes('ceiling') ? 'ceiling'
    : selectedSurface ? 'wall' : null;

  const appliedCount = surfaces.filter(s => s.appliedMaterialId).length;

  return (
    <div className="h-screen bg-zinc-950 text-white flex flex-col overflow-hidden">

      {/* ── Header ─────────────────────────────────────────────────────── */}
      <header className="flex-shrink-0 flex items-center gap-3 px-5 h-12 bg-zinc-900 border-b border-zinc-800">
        <button
          onClick={onBack}
          className="flex items-center gap-1.5 text-zinc-400 hover:text-white transition-colors text-sm"
        >
          <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
            <path d="M9 11L5 7l4-4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
          Rooms
        </button>

        <div className="h-4 w-px bg-zinc-800" />

        <span className="text-sm font-medium text-zinc-200 truncate max-w-[200px]">{roomLabel}</span>

        {appliedCount > 0 && (
          <span className="text-[10px] bg-emerald-500/20 text-emerald-400 px-2 py-0.5 rounded-full">
            {appliedCount} surface{appliedCount > 1 ? 's' : ''} tiled
          </span>
        )}

        <div className="flex-1" />

        {isLoading && (
          <div className="flex items-center gap-1.5 text-blue-400 text-xs animate-pulse">
            <svg className="animate-spin" width="12" height="12" viewBox="0 0 12 12" fill="none">
              <circle cx="6" cy="6" r="5" stroke="currentColor" strokeWidth="1.5" strokeDasharray="8 8" strokeLinecap="round"/>
            </svg>
            Applying…
          </div>
        )}

        {compareAvailable && onToggleCompare && (
          <button
            onClick={onToggleCompare}
            className={`flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg border transition-all ${
              compareActive
                ? 'bg-white text-zinc-900 border-white'
                : 'border-zinc-700 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200'
            }`}
          >
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
              <line x1="6" y1="1" x2="6" y2="11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/>
              <path d="M3 4L6 1l3 3M3 8l3 3 3-3" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
            </svg>
            {compareActive ? 'Exit compare' : 'Compare'}
          </button>
        )}
      </header>

      {/* ── Body ───────────────────────────────────────────────────────── */}
      <div className="flex flex-1 min-h-0">

        {/* Main content (viewer takes all available space) */}
        <main className="flex-1 min-w-0 relative">
          {children}
        </main>

        {/* ── Right sidebar ──────────────────────────────────────────── */}
        <aside className="w-[300px] flex-shrink-0 bg-zinc-900 border-l border-zinc-800 flex flex-col">

          {/* Tab bar */}
          <div className="flex border-b border-zinc-800 flex-shrink-0">
            {([
              { id: 'surfaces', label: 'Surfaces' },
              { id: 'tiles',    label: 'Tiles' },
              { id: 'settings', label: 'Settings' },
            ] as { id: SideTab; label: string }[]).map(t => (
              <button
                key={t.id}
                onClick={() => setSideTab(t.id)}
                className={`flex-1 py-2.5 text-xs font-medium transition-colors ${
                  sideTab === t.id
                    ? 'text-white border-b-2 border-blue-500'
                    : 'text-zinc-500 hover:text-zinc-300'
                }`}
              >
                {t.label}
                {t.id === 'surfaces' && appliedCount > 0 && (
                  <span className="ml-1 text-emerald-500">·</span>
                )}
              </button>
            ))}
          </div>

          {/* Tab content */}
          <div className="flex-1 min-h-0 overflow-hidden">
            {sideTab === 'surfaces' && (
              <div className="h-full overflow-y-auto">
                <SurfacePanel
                  surfaces={surfaces}
                  selectedName={selectedSurface}
                  onSelect={handleSelectSurface}
                  onClear={onClearSurface}
                />
              </div>
            )}

            {sideTab === 'tiles' && (
              <TileCatalog
                selectedId={selectedMaterial?.id ?? null}
                surfaceHint={surfaceHint as any}
                onSelect={onSelectMaterial}
              />
            )}

            {sideTab === 'settings' && (
              <div className="overflow-y-auto h-full">
                <TileControls settings={tileSettings} onChange={onSettingsChange} />
              </div>
            )}
          </div>

          {/* Sidebar footer hint */}
          {sideTab === 'surfaces' && !selectedSurface && (
            <div className="flex-shrink-0 border-t border-zinc-800 px-4 py-2.5 text-[10px] text-zinc-700 text-center">
              Click a surface in the image or select above
            </div>
          )}
          {sideTab === 'tiles' && !selectedSurface && (
            <div className="flex-shrink-0 border-t border-zinc-800 px-4 py-2.5 text-[10px] text-zinc-700 text-center">
              Select a surface first to apply a tile
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}
