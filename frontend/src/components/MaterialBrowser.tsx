import { useEffect, useState } from 'react';
import type { MaterialInfo } from '../types';
import { listMaterials } from '../hooks/useApi';

type Category = 'all' | 'floor' | 'wall' | 'ceiling';

const CATEGORY_LABELS: Record<Category, string> = {
  all: 'All',
  floor: 'Floor',
  wall: 'Wall',
  ceiling: 'Ceiling',
};

const CATEGORY_ICONS: Record<Category, string> = {
  all: '◼',
  floor: '▬',
  wall: '▋',
  ceiling: '▀',
};

interface Props {
  selectedId: string | null;
  onSelect: (material: MaterialInfo) => void;
  /** Pre-select a category based on the surface the user clicked */
  surfaceHint?: 'floor' | 'wall' | 'ceiling' | null;
}

export default function MaterialBrowser({ selectedId, onSelect, surfaceHint }: Props) {
  const [materials, setMaterials] = useState<MaterialInfo[]>([]);
  const [loading, setLoading] = useState(true);
  const [activeCategory, setActiveCategory] = useState<Category>(surfaceHint ?? 'all');
  const [search, setSearch] = useState('');

  useEffect(() => {
    listMaterials()
      .then(setMaterials)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  // When the parent tells us which surface is selected, auto-switch category
  useEffect(() => {
    if (surfaceHint) setActiveCategory(surfaceHint);
  }, [surfaceHint]);

  const filtered = materials.filter((m) => {
    const matchCat = activeCategory === 'all' || m.category === activeCategory || m.category === 'all';
    const matchSearch = m.name.toLowerCase().includes(search.toLowerCase());
    return matchCat && matchSearch;
  });

  const counts: Record<Category, number> = {
    all: materials.length,
    floor: materials.filter((m) => m.category === 'floor').length,
    wall: materials.filter((m) => m.category === 'wall').length,
    ceiling: materials.filter((m) => m.category === 'ceiling').length,
  };

  if (loading) {
    return (
      <div className="flex flex-col gap-2 p-3">
        {[...Array(6)].map((_, i) => (
          <div key={i} className="h-16 bg-gray-800 rounded animate-pulse" />
        ))}
      </div>
    );
  }

  if (materials.length === 0) {
    return (
      <div className="p-3 text-sm text-gray-400">
        <p>No tile textures found.</p>
        <p className="text-xs mt-1 text-gray-500">
          Run <code className="bg-gray-800 px-1 rounded">python download_textures.py</code> to fetch real tiles.
        </p>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full">
      {/* Category tabs */}
      <div className="flex border-b border-gray-800 flex-shrink-0">
        {(['all', 'floor', 'wall', 'ceiling'] as Category[]).map((cat) => (
          <button
            key={cat}
            onClick={() => setActiveCategory(cat)}
            title={CATEGORY_LABELS[cat]}
            className={`flex-1 py-2 text-xs flex flex-col items-center gap-0.5 transition-colors ${
              activeCategory === cat
                ? 'text-blue-400 border-b-2 border-blue-400 bg-blue-950/20'
                : 'text-gray-500 hover:text-gray-300'
            }`}
          >
            <span className="text-[10px]">{CATEGORY_ICONS[cat]}</span>
            <span>{CATEGORY_LABELS[cat]}</span>
            {counts[cat] > 0 && (
              <span className="text-[9px] text-gray-600">{counts[cat]}</span>
            )}
          </button>
        ))}
      </div>

      {/* Search */}
      <div className="p-2 flex-shrink-0">
        <input
          type="text"
          placeholder={`Search ${CATEGORY_LABELS[activeCategory].toLowerCase()} tiles...`}
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="w-full px-2 py-1 bg-gray-800 border border-gray-700 rounded text-sm text-white placeholder-gray-500 outline-none focus:border-blue-500"
        />
      </div>

      {/* Grid */}
      <div className="flex-1 overflow-y-auto p-2">
        {filtered.length === 0 ? (
          <p className="text-xs text-gray-500 p-2">No tiles match "{search}"</p>
        ) : (
          <div className="grid grid-cols-2 gap-2">
            {filtered.map((m) => (
              <button
                key={m.id}
                onClick={() => onSelect(m)}
                className={`rounded overflow-hidden border-2 transition-all group ${
                  m.id === selectedId
                    ? 'border-blue-500 shadow-lg shadow-blue-500/20'
                    : 'border-transparent hover:border-gray-600'
                }`}
              >
                <div className="relative aspect-square overflow-hidden bg-gray-800">
                  <img
                    src={m.thumbnail_url}
                    alt={m.name}
                    className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-200"
                  />
                  {/* Size badge */}
                  <div className="absolute bottom-0 left-0 right-0 bg-black/60 text-[9px] text-gray-300 px-1 py-0.5 text-center opacity-0 group-hover:opacity-100 transition-opacity">
                    {m.width_mm}×{m.height_mm}mm
                  </div>
                </div>
                <div className="text-xs text-gray-300 px-1 py-1 truncate text-left bg-gray-900">
                  {m.name}
                </div>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
