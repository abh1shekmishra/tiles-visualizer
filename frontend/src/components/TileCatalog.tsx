import { useEffect, useRef, useState } from 'react';
import type { MaterialInfo } from '../types';
import { listMaterials } from '../hooks/useApi';

type Category = 'all' | 'floor' | 'wall' | 'ceiling';

interface Props {
  selectedId: string | null;
  surfaceHint?: Category | null;
  onSelect: (m: MaterialInfo) => void;
}

const CATEGORY_LABELS: Record<Category, string> = {
  all: 'All', floor: 'Floor', wall: 'Wall', ceiling: 'Ceiling',
};

export default function TileCatalog({ selectedId, surfaceHint, onSelect }: Props) {
  const [all, setAll] = useState<MaterialInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [tab, setTab] = useState<Category>(surfaceHint ?? 'all');
  const [search, setSearch] = useState('');
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  useEffect(() => {
    listMaterials().then(setAll).catch(console.error).finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    if (surfaceHint) setTab(surfaceHint);
  }, [surfaceHint]);

  const visible = all.filter(m => {
    const matchTab = tab === 'all' || m.category === tab || m.category === 'all';
    const matchSearch = m.name.toLowerCase().includes(search.toLowerCase());
    return matchTab && matchSearch;
  });

  const counts: Record<Category, number> = {
    all: all.length,
    floor: all.filter(m => m.category === 'floor').length,
    wall: all.filter(m => m.category === 'wall').length,
    ceiling: all.filter(m => m.category === 'ceiling').length,
  };

  return (
    <div className="flex flex-col h-full">
      {/* Category tabs */}
      <div className="flex px-3 pt-3 gap-1 flex-shrink-0">
        {(['all', 'floor', 'wall', 'ceiling'] as Category[]).map(cat => (
          <button
            key={cat}
            onClick={() => setTab(cat)}
            className={`flex-1 py-1.5 text-[11px] font-medium rounded-lg transition-all ${
              tab === cat
                ? 'bg-zinc-700 text-white'
                : 'text-zinc-500 hover:text-zinc-300 hover:bg-zinc-800/50'
            }`}
          >
            {CATEGORY_LABELS[cat]}
            {counts[cat] > 0 && tab !== cat && (
              <span className="ml-1 text-zinc-600 font-normal">{counts[cat]}</span>
            )}
          </button>
        ))}
      </div>

      {/* Search */}
      <div className="px-3 pt-2 pb-1 flex-shrink-0">
        <div className="relative">
          <svg className="absolute left-2.5 top-1/2 -translate-y-1/2 text-zinc-600" width="12" height="12" viewBox="0 0 12 12" fill="none">
            <circle cx="5" cy="5" r="4" stroke="currentColor" strokeWidth="1.5"/>
            <path d="M8.5 8.5L11 11" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/>
          </svg>
          <input
            type="text"
            placeholder="Search tiles…"
            value={search}
            onChange={e => setSearch(e.target.value)}
            className="w-full pl-7 pr-3 py-1.5 bg-zinc-800/60 border border-zinc-700/50 rounded-lg text-xs text-zinc-200 placeholder-zinc-600 focus:outline-none focus:border-zinc-500"
          />
        </div>
      </div>

      {/* Grid */}
      <div className="flex-1 overflow-y-auto px-3 pb-3">
        {loading ? (
          <div className="grid grid-cols-2 gap-2 pt-2">
            {[...Array(8)].map((_, i) => (
              <div key={i} className="aspect-square rounded-xl bg-zinc-800 animate-pulse" />
            ))}
          </div>
        ) : visible.length === 0 ? (
          <div className="flex items-center justify-center h-32 text-zinc-600 text-xs">
            No tiles match "{search}"
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-2 pt-2">
            {visible.map(m => (
              <TileCard
                key={m.id}
                material={m}
                isSelected={m.id === selectedId}
                isHovered={hoveredId === m.id}
                onHover={setHoveredId}
                onSelect={onSelect}
              />
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

/* ── Tile card ──────────────────────────────────────────────────────────── */

function TileCard({ material: m, isSelected, isHovered, onHover, onSelect }: {
  material: MaterialInfo;
  isSelected: boolean;
  isHovered: boolean;
  onHover: (id: string | null) => void;
  onSelect: (m: MaterialInfo) => void;
}) {
  return (
    <button
      onClick={() => onSelect(m)}
      onMouseEnter={() => onHover(m.id)}
      onMouseLeave={() => onHover(null)}
      className={`relative rounded-xl overflow-hidden transition-all duration-150 ${
        isSelected
          ? 'ring-2 ring-blue-500 ring-offset-2 ring-offset-zinc-950 shadow-lg shadow-blue-500/20'
          : 'hover:ring-1 hover:ring-zinc-600 hover:ring-offset-1 hover:ring-offset-zinc-950'
      }`}
    >
      {/* Image */}
      <div className="aspect-square bg-zinc-800">
        <img
          src={m.thumbnail_url}
          alt={m.name}
          className={`w-full h-full object-cover transition-transform duration-200 ${isHovered ? 'scale-110' : 'scale-100'}`}
        />
      </div>

      {/* Hover overlay */}
      <div className={`absolute inset-0 bg-gradient-to-t from-black/80 via-black/20 to-transparent flex flex-col justify-end p-2 transition-opacity duration-150 ${isHovered || isSelected ? 'opacity-100' : 'opacity-0'}`}>
        <div className="text-white text-[10px] font-medium leading-tight truncate">{m.name}</div>
        <div className="text-zinc-400 text-[9px]">{m.width_mm}×{m.height_mm}mm</div>
      </div>

      {/* Name always visible (small, bottom) */}
      {!isHovered && !isSelected && (
        <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-black/70 to-transparent px-1.5 pt-4 pb-1">
          <div className="text-white text-[9px] truncate leading-tight">{m.name}</div>
        </div>
      )}

      {/* Selected checkmark */}
      {isSelected && (
        <div className="absolute top-1.5 right-1.5 w-5 h-5 rounded-full bg-blue-500 flex items-center justify-center shadow">
          <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
            <path d="M2 5l2.5 2.5L8 3" stroke="white" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
        </div>
      )}
    </button>
  );
}
