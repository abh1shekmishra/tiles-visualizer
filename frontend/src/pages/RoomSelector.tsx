import { useEffect, useState } from 'react';
import type { PanoramaOption, Room2DOption } from '../hooks/useApi';
import { getPanoramas, getRooms2d } from '../hooks/useApi';

type Mode = 'panorama' | 'room2d';

interface Props {
  mode: Mode;
  onSelect: (item: PanoramaOption | Room2DOption) => void;
  onBack: () => void;
}

export default function RoomSelector({ mode, onSelect, onBack }: Props) {
  const [items, setItems] = useState<(PanoramaOption | Room2DOption)[]>([]);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    const fn = mode === 'panorama' ? getPanoramas : getRooms2d;
    fn().then(setItems).catch(console.error).finally(() => setLoading(false));
  }, [mode]);

  const isPano = mode === 'panorama';

  return (
    <div className="min-h-screen bg-zinc-950 text-white flex flex-col">

      {/* Header */}
      <header className="flex items-center gap-4 px-8 py-5 border-b border-zinc-900">
        <button
          onClick={onBack}
          className="flex items-center gap-1.5 text-zinc-400 hover:text-white transition-colors text-sm"
        >
          <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
            <path d="M10 12L6 8l4-4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
          Back
        </button>
        <div className="h-4 w-px bg-zinc-800" />
        <div className="flex items-center gap-2">
          <div className={`w-2 h-2 rounded-full ${isPano ? 'bg-blue-400' : 'bg-emerald-400'}`} />
          <span className="text-sm font-medium">{isPano ? '360° Panoramas' : 'Room Photos'}</span>
        </div>
        <span className="text-xs text-zinc-600 ml-1">— all surfaces pre-detected, no waiting</span>
      </header>

      {/* Cards */}
      <main className="flex-1 flex items-center justify-center px-8 py-12">
        {loading ? (
          <div className="flex gap-5">
            {[1,2,3].map(i => (
              <div key={i} className="w-72 h-80 rounded-2xl bg-zinc-900 animate-pulse" />
            ))}
          </div>
        ) : (
          <div className="flex gap-5 flex-wrap justify-center">
            {items.map((item, i) => (
              <RoomCard
                key={item.id}
                item={item}
                index={i}
                accent={isPano ? 'blue' : 'emerald'}
                onSelect={onSelect}
              />
            ))}
          </div>
        )}
      </main>

      {/* Hint */}
      <footer className="text-center pb-8 text-xs text-zinc-700">
        Click any room to open the tile visualizer
      </footer>
    </div>
  );
}

/* ── Room card ──────────────────────────────────────────────────────────── */

function RoomCard({ item, index, accent, onSelect }: {
  item: PanoramaOption | Room2DOption;
  index: number;
  accent: 'blue' | 'emerald';
  onSelect: (item: PanoramaOption | Room2DOption) => void;
}) {
  const [hovered, setHovered] = useState(false);
  const ring = accent === 'blue'
    ? 'group-hover:ring-blue-500/50 group-hover:shadow-blue-500/10'
    : 'group-hover:ring-emerald-500/50 group-hover:shadow-emerald-500/10';
  const badge = accent === 'blue' ? 'bg-blue-500/20 text-blue-300' : 'bg-emerald-500/20 text-emerald-300';
  const surfaceColors: Record<string, string> = {
    floor: '#f59e0b', wall: '#3b82f6', ceiling: '#8b5cf6',
  };

  return (
    <button
      onClick={() => onSelect(item)}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      className={`group w-72 rounded-2xl overflow-hidden border border-zinc-800 bg-zinc-900 text-left
        transition-all duration-200 hover:border-zinc-600 hover:shadow-2xl hover:scale-[1.02] ${ring} hover:ring-2`}
    >
      {/* Thumbnail */}
      <div className="relative h-48 overflow-hidden bg-zinc-800">
        <img
          src={item.thumbnail_url}
          alt={item.label}
          className={`w-full h-full object-cover transition-transform duration-300 ${hovered ? 'scale-105' : 'scale-100'}`}
        />
        {/* Overlay on hover */}
        <div className={`absolute inset-0 bg-black/40 flex items-center justify-center transition-opacity duration-200 ${hovered ? 'opacity-100' : 'opacity-0'}`}>
          <div className="bg-white text-zinc-900 text-sm font-semibold px-4 py-2 rounded-full">
            Open room →
          </div>
        </div>
        {/* Surface count */}
        <div className={`absolute top-3 right-3 text-[10px] font-medium px-2 py-0.5 rounded-full ${badge}`}>
          {item.surfaces.length} surfaces
        </div>
      </div>

      {/* Info */}
      <div className="p-4">
        <div className="font-semibold text-sm text-zinc-100 mb-2">{item.label}</div>
        <div className="flex gap-1.5 flex-wrap">
          {item.surfaces.map(s => (
            <span
              key={s.name}
              className="flex items-center gap-1 text-[10px] text-zinc-400 bg-zinc-800 rounded-full px-2 py-0.5"
            >
              <span
                className="w-1.5 h-1.5 rounded-full flex-shrink-0"
                style={{ backgroundColor: surfaceColors[s.name] ?? '#6b7280' }}
              />
              {s.label}
            </span>
          ))}
        </div>
      </div>
    </button>
  );
}
