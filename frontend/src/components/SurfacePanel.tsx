type SurfaceEntry = {
  name: string;
  label: string;
  appliedMaterialId: string | null;
  appliedMaterialName?: string;
  appliedMaterialUrl?: string;
};

const SURFACE_COLORS: Record<string, string> = {
  floor: '#f59e0b',
  wall: '#3b82f6',
  ceiling: '#8b5cf6',
};

function dotColor(name: string) {
  return SURFACE_COLORS[name] ?? '#6b7280';
}

interface Props {
  surfaces: SurfaceEntry[];
  selectedName: string | null;
  onSelect: (name: string) => void;
  onClear: (name: string) => void;
}

export default function SurfacePanel({ surfaces, selectedName, onSelect, onClear }: Props) {
  return (
    <div className="p-3 space-y-1.5">
      <div className="flex items-center justify-between mb-3">
        <span className="text-[11px] font-semibold text-zinc-500 uppercase tracking-widest">Surfaces</span>
        <span className="text-[10px] text-zinc-700">click to select</span>
      </div>

      {surfaces.map(s => {
        const isSelected = selectedName === s.name;
        const hasColor = dotColor(s.name);
        const applied = !!s.appliedMaterialId;

        return (
          <div
            key={s.name}
            onClick={() => onSelect(s.name)}
            className={`group relative flex items-center gap-3 px-3 py-2.5 rounded-xl cursor-pointer transition-all duration-150 ${
              isSelected
                ? 'bg-zinc-800 ring-1 ring-zinc-600'
                : 'hover:bg-zinc-800/50'
            }`}
          >
            {/* Color dot / applied indicator */}
            <div className="flex-shrink-0 relative">
              <div
                className={`w-3 h-3 rounded-full transition-all ${applied ? 'ring-2 ring-offset-1 ring-offset-zinc-900' : ''}`}
                style={{
                  backgroundColor: applied ? '#22c55e' : hasColor,
                  boxShadow: isSelected ? `0 0 0 2px ${applied ? '#22c55e' : hasColor}40` : undefined,
                }}
              />
            </div>

            {/* Label + applied material name */}
            <div className="flex-1 min-w-0">
              <div className={`text-sm font-medium leading-none mb-0.5 ${isSelected ? 'text-white' : 'text-zinc-300'}`}>
                {s.label}
              </div>
              {applied && s.appliedMaterialName && (
                <div className="text-[10px] text-zinc-500 truncate">{s.appliedMaterialName}</div>
              )}
              {!applied && (
                <div className="text-[10px] text-zinc-700">No tile applied</div>
              )}
            </div>

            {/* Applied tile thumbnail */}
            {applied && s.appliedMaterialUrl && (
              <div className="flex-shrink-0 w-7 h-7 rounded-md overflow-hidden border border-zinc-700">
                <img src={s.appliedMaterialUrl} alt="" className="w-full h-full object-cover" />
              </div>
            )}

            {/* Clear button */}
            {applied && (
              <button
                onClick={e => { e.stopPropagation(); onClear(s.name); }}
                className="flex-shrink-0 w-5 h-5 rounded-full text-zinc-600 hover:text-red-400 hover:bg-red-400/10 flex items-center justify-center transition-colors opacity-0 group-hover:opacity-100"
                title="Remove tile"
              >
                <svg width="8" height="8" viewBox="0 0 8 8" fill="none">
                  <path d="M1 1l6 6M7 1L1 7" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"/>
                </svg>
              </button>
            )}

            {/* Arrow indicator when selected */}
            {isSelected && !applied && (
              <div className="flex-shrink-0 text-zinc-600">
                <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
                  <path d="M4 2l4 4-4 4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
                </svg>
              </div>
            )}
          </div>
        );
      })}

      {surfaces.length === 0 && (
        <div className="text-center py-8 text-zinc-700 text-xs">No surfaces detected</div>
      )}
    </div>
  );
}

export type { SurfaceEntry };
