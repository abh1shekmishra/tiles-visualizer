import type { TileSettings } from '../types';

interface Props {
  settings: TileSettings;
  onChange: (s: TileSettings) => void;
}

const LAYOUTS = [
  { value: 'grid',        label: 'Grid',        icon: '⊞' },
  { value: 'brick',       label: 'Brick',       icon: '⊟' },
  { value: 'herringbone', label: 'Herringbone', icon: '⊠' },
] as const;

const ROTATIONS = [0, 45, 90] as const;

export default function TileControls({ settings, onChange }: Props) {
  const set = (p: Partial<TileSettings>) => onChange({ ...settings, ...p });

  return (
    <div className="p-4 space-y-5">
      <div>
        <label className="text-[11px] font-semibold text-zinc-500 uppercase tracking-widest block mb-3">
          Tile size
        </label>
        <div className="grid grid-cols-2 gap-2">
          <NumberField
            label="Width (mm)"
            value={settings.widthMm}
            min={50}
            onChange={v => set({ widthMm: v })}
          />
          <NumberField
            label="Height (mm)"
            value={settings.heightMm}
            min={50}
            onChange={v => set({ heightMm: v })}
          />
        </div>
      </div>

      <div>
        <label className="text-[11px] font-semibold text-zinc-500 uppercase tracking-widest block mb-3">
          Grout
        </label>
        <div className="grid grid-cols-2 gap-2">
          <NumberField
            label="Width (mm)"
            value={settings.groutWidthMm}
            min={0}
            onChange={v => set({ groutWidthMm: v })}
          />
          <div>
            <div className="text-xs text-zinc-500 mb-1">Color</div>
            <div className="relative">
              <input
                type="color"
                value={settings.groutColor}
                onChange={e => set({ groutColor: e.target.value })}
                className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
              />
              <div className="flex items-center gap-2 px-2.5 py-1.5 bg-zinc-800 border border-zinc-700 rounded-lg text-xs text-zinc-300 pointer-events-none">
                <div className="w-3.5 h-3.5 rounded flex-shrink-0 border border-zinc-600" style={{ backgroundColor: settings.groutColor }} />
                {settings.groutColor.toUpperCase()}
              </div>
            </div>
          </div>
        </div>
      </div>

      <div>
        <label className="text-[11px] font-semibold text-zinc-500 uppercase tracking-widest block mb-3">
          Layout pattern
        </label>
        <div className="flex gap-1.5">
          {LAYOUTS.map(l => (
            <button
              key={l.value}
              onClick={() => set({ layout: l.value })}
              className={`flex-1 flex flex-col items-center gap-1 py-2.5 rounded-xl text-xs border transition-all ${
                settings.layout === l.value
                  ? 'border-blue-500 bg-blue-500/10 text-blue-300'
                  : 'border-zinc-700 text-zinc-500 hover:border-zinc-600 hover:text-zinc-300'
              }`}
            >
              <span className="text-lg">{l.icon}</span>
              <span>{l.label}</span>
            </button>
          ))}
        </div>
      </div>

      <div>
        <label className="text-[11px] font-semibold text-zinc-500 uppercase tracking-widest block mb-3">
          Rotation
        </label>
        <div className="flex gap-1.5">
          {ROTATIONS.map(r => (
            <button
              key={r}
              onClick={() => set({ rotation: r })}
              className={`flex-1 py-1.5 rounded-lg text-xs border transition-all ${
                settings.rotation === r
                  ? 'border-blue-500 bg-blue-500/10 text-blue-300'
                  : 'border-zinc-700 text-zinc-500 hover:border-zinc-600 hover:text-zinc-300'
              }`}
            >
              {r}°
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

function NumberField({ label, value, min, onChange }: {
  label: string; value: number; min: number; onChange: (v: number) => void;
}) {
  return (
    <div>
      <div className="text-xs text-zinc-500 mb-1">{label}</div>
      <input
        type="number"
        value={value}
        min={min}
        onChange={e => onChange(Math.max(min, +e.target.value))}
        className="w-full px-2.5 py-1.5 bg-zinc-800 border border-zinc-700 rounded-lg text-sm text-zinc-200 focus:outline-none focus:border-zinc-500 transition-colors"
      />
    </div>
  );
}
