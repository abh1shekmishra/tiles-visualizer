import { useEffect, useState } from 'react';

type Mode = 'panorama' | 'room2d';
interface Props { onSelect: (mode: Mode) => void; }

// Real tile swatches from our catalog — shown as floating chips
const TILE_SAMPLES = [
  { label: 'White Marble',     color: '#f0ece4' },
  { label: 'White Subway',     color: '#e8e8e8' },
  { label: 'Exposed Brick',    color: '#b05c3a' },
  { label: 'Black Marble',     color: '#2a2a2a' },
  { label: 'Blue Hex Mosaic',  color: '#3b7cc4' },
  { label: 'Warm Travertine',  color: '#c8a97a' },
  { label: 'Polished Concrete',color: '#9a9a9a' },
  { label: 'Glazed Terracotta',color: '#c1603a' },
];

export default function LandingPage({ onSelect }: Props) {
  const [mounted, setMounted] = useState(false);
  useEffect(() => { const t = setTimeout(() => setMounted(true), 50); return () => clearTimeout(t); }, []);

  return (
    <div className="min-h-screen bg-[#080810] text-white overflow-hidden relative flex flex-col">

      {/* ── Ambient gradient orbs ─────────────────────────────────── */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <div className="absolute top-[-20%] left-[-10%] w-[70vw] h-[70vw] rounded-full opacity-[0.07]"
          style={{ background: 'radial-gradient(circle, #6366f1 0%, transparent 70%)', animation: 'drift1 18s ease-in-out infinite alternate' }} />
        <div className="absolute bottom-[-15%] right-[-5%] w-[55vw] h-[55vw] rounded-full opacity-[0.06]"
          style={{ background: 'radial-gradient(circle, #3b82f6 0%, transparent 70%)', animation: 'drift2 22s ease-in-out infinite alternate' }} />
        <div className="absolute top-[40%] right-[20%] w-[30vw] h-[30vw] rounded-full opacity-[0.04]"
          style={{ background: 'radial-gradient(circle, #a855f7 0%, transparent 70%)', animation: 'drift3 14s ease-in-out infinite alternate' }} />
      </div>

      {/* ── Noise texture overlay ─────────────────────────────────── */}
      <div className="pointer-events-none absolute inset-0 opacity-[0.025]"
        style={{ backgroundImage: `url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E")`, backgroundRepeat: 'repeat', backgroundSize: '128px' }} />

      {/* ── Nav ───────────────────────────────────────────────────── */}
      <nav className={`relative z-10 flex items-center justify-between px-8 py-6 transition-all duration-700 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 -translate-y-2'}`}>
        <div className="flex items-center gap-2.5">
          <div className="w-8 h-8 rounded-xl bg-gradient-to-br from-blue-500 to-violet-600 flex items-center justify-center shadow-lg shadow-blue-500/30">
            <svg width="18" height="18" viewBox="0 0 18 18" fill="none">
              <rect x="1" y="9" width="7" height="8" rx="1.5" fill="white" opacity="0.9"/>
              <rect x="10" y="4" width="7" height="13" rx="1.5" fill="white"/>
              <rect x="1" y="1" width="7" height="6" rx="1.5" fill="white" opacity="0.55"/>
            </svg>
          </div>
          <span className="font-bold text-[16px] tracking-tight bg-gradient-to-r from-white to-zinc-400 bg-clip-text text-transparent">
            TilesViz
          </span>
        </div>

        <div className="flex items-center gap-3">
          <div className="hidden sm:flex items-center gap-1.5 text-[11px] text-zinc-500 bg-zinc-900/80 border border-zinc-800 rounded-full px-3 py-1.5 backdrop-blur-sm">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse flex-shrink-0" />
            Mask2Former · GroundingDINO · SAM2
          </div>
        </div>
      </nav>

      {/* ── Hero ──────────────────────────────────────────────────── */}
      <main className="relative z-10 flex-1 flex flex-col items-center justify-center px-6 pt-4 pb-16">

        {/* Eyebrow */}
        <div className={`mb-6 transition-all duration-700 delay-100 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-4'}`}>
          <span className="inline-flex items-center gap-2 text-[11px] font-semibold tracking-widest uppercase text-blue-400/80 border border-blue-500/20 bg-blue-500/5 rounded-full px-4 py-1.5">
            <svg width="10" height="10" viewBox="0 0 10 10" fill="none">
              <path d="M5 1l1.2 2.4L9 4.1 6.8 6.2l.5 2.8L5 7.6 2.7 9l.5-2.8L1 4.1l2.8-.7z" fill="currentColor"/>
            </svg>
            AI-powered tile visualization
          </span>
        </div>

        {/* Headline */}
        <div className={`text-center mb-6 transition-all duration-700 delay-150 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-4'}`}>
          <h1 className="text-[clamp(2.8rem,7vw,5.5rem)] font-black tracking-tight leading-[0.95] mb-3">
            <span className="block text-white">See it before</span>
            <span className="block bg-gradient-to-r from-blue-400 via-violet-400 to-blue-300 bg-clip-text text-transparent">
              you tile it.
            </span>
          </h1>
          <p className="text-zinc-400 text-[clamp(0.95rem,2vw,1.15rem)] max-w-lg mx-auto leading-relaxed mt-4">
            Upload any room photo. AI detects every surface. Apply real-world tiles instantly — photorealistic, zero guesswork.
          </p>
        </div>

        {/* CTA buttons */}
        <div className={`flex flex-wrap gap-3 justify-center mb-12 transition-all duration-700 delay-200 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-4'}`}>
          <button
            onClick={() => onSelect('panorama')}
            className="group relative flex items-center gap-2.5 bg-white text-zinc-900 font-semibold text-sm px-6 py-3 rounded-full hover:bg-zinc-100 transition-all duration-150 shadow-lg shadow-white/10"
          >
            <span className="text-base">🔮</span>
            360° Panorama
            <svg className="group-hover:translate-x-0.5 transition-transform" width="14" height="14" viewBox="0 0 14 14" fill="none">
              <path d="M3 7h8M7 3l4 4-4 4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
            </svg>
          </button>
          <button
            onClick={() => onSelect('room2d')}
            className="group flex items-center gap-2.5 text-white font-semibold text-sm px-6 py-3 rounded-full border border-zinc-700 hover:border-zinc-500 hover:bg-zinc-900 transition-all duration-150"
          >
            <span className="text-base">📷</span>
            Room Photo
            <svg className="group-hover:translate-x-0.5 transition-transform" width="14" height="14" viewBox="0 0 14 14" fill="none">
              <path d="M3 7h8M7 3l4 4-4 4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
            </svg>
          </button>
        </div>

        {/* ── Hero visual card ──────────────────────────────────── */}
        <div className={`w-full max-w-4xl transition-all duration-1000 delay-300 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-8'}`}>
          <div className="relative rounded-2xl overflow-hidden border border-zinc-800 shadow-2xl shadow-black/60 bg-zinc-900">

            {/* Fake browser chrome */}
            <div className="flex items-center gap-1.5 px-4 py-3 bg-zinc-900 border-b border-zinc-800">
              <div className="w-3 h-3 rounded-full bg-zinc-700" />
              <div className="w-3 h-3 rounded-full bg-zinc-700" />
              <div className="w-3 h-3 rounded-full bg-zinc-700" />
              <div className="ml-3 flex-1 bg-zinc-800 rounded-md h-5 flex items-center px-3">
                <span className="text-[10px] text-zinc-600">tilesviz.app</span>
              </div>
            </div>

            {/* App UI preview */}
            <div className="flex h-[340px]">
              {/* Left panel mockup */}
              <div className="w-[220px] flex-shrink-0 bg-zinc-900 border-r border-zinc-800 flex flex-col p-3 gap-2">
                {/* Tabs */}
                <div className="flex gap-1 bg-zinc-800/50 rounded-lg p-0.5">
                  {['Surfaces','Tiles','Settings'].map((t, i) => (
                    <div key={t} className={`flex-1 text-center text-[9px] py-1 rounded-md ${i === 1 ? 'bg-zinc-700 text-zinc-200' : 'text-zinc-600'}`}>{t}</div>
                  ))}
                </div>
                {/* Category tabs */}
                <div className="flex gap-1">
                  {['All','Floor','Wall','Ceiling'].map((c, i) => (
                    <div key={c} className={`flex-1 text-center text-[8px] py-1 rounded-lg ${i === 1 ? 'bg-zinc-700 text-white' : 'text-zinc-600'}`}>{c}</div>
                  ))}
                </div>
                {/* Tile grid */}
                <div className="grid grid-cols-2 gap-1.5 flex-1">
                  {TILE_SAMPLES.slice(0, 6).map((t, i) => (
                    <div key={i} className={`aspect-square rounded-lg overflow-hidden relative ${i === 0 ? 'ring-2 ring-blue-500 ring-offset-1 ring-offset-zinc-900' : ''}`}
                      style={{ backgroundColor: t.color }}>
                      {i === 0 && (
                        <div className="absolute top-0.5 right-0.5 w-3 h-3 bg-blue-500 rounded-full flex items-center justify-center">
                          <svg width="6" height="6" viewBox="0 0 6 6" fill="none"><path d="M1 3l1.5 1.5L5 1.5" stroke="white" strokeWidth="1" strokeLinecap="round" strokeLinejoin="round"/></svg>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </div>

              {/* Room image */}
              <div className="flex-1 relative overflow-hidden bg-zinc-950">
                <img
                  src="/static/pano_real/room_panorama.jpg"
                  alt="Room preview"
                  className="w-full h-full object-cover opacity-90"
                  onError={e => { (e.target as HTMLImageElement).style.display = 'none'; }}
                />
                {/* Tile overlay simulation */}
                <div className="absolute inset-0"
                  style={{
                    background: 'linear-gradient(to bottom, transparent 40%, rgba(8,8,16,0.4) 100%)',
                  }}
                />
                {/* Before/after divider */}
                <div className="absolute top-0 bottom-0 left-1/2 w-px bg-white/60">
                  <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-7 h-7 bg-white rounded-full shadow-lg flex items-center justify-center">
                    <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
                      <path d="M3 4L1 6l2 2M9 4l2 2-2 2" stroke="#18181b" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
                    </svg>
                  </div>
                </div>
                {/* Labels */}
                <div className="absolute top-2 left-2 bg-black/50 backdrop-blur-sm text-[9px] text-white px-2 py-0.5 rounded-full">Before</div>
                <div className="absolute top-2 right-2 bg-blue-500/80 backdrop-blur-sm text-[9px] text-white px-2 py-0.5 rounded-full">After</div>
                {/* Surface badges floating */}
                <div className="absolute bottom-3 left-3 flex gap-1.5">
                  {[
                    { label: 'Floor', color: '#f59e0b' },
                    { label: 'Wall',  color: '#3b82f6' },
                  ].map(b => (
                    <div key={b.label} className="flex items-center gap-1 bg-black/60 backdrop-blur-sm rounded-full px-2 py-0.5">
                      <div className="w-1.5 h-1.5 rounded-full" style={{ backgroundColor: b.color }} />
                      <span className="text-[9px] text-white font-medium">{b.label} ✓</span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </div>

          {/* Tile swatch strip under the card */}
          <div className="flex gap-2 mt-4 justify-center flex-wrap">
            {TILE_SAMPLES.map((t, i) => (
              <div
                key={i}
                className="group flex items-center gap-1.5 bg-zinc-900/60 border border-zinc-800 rounded-full px-2.5 py-1 text-[10px] text-zinc-500 hover:border-zinc-600 hover:text-zinc-300 transition-all cursor-default"
              >
                <div className="w-3 h-3 rounded-full flex-shrink-0 border border-zinc-700" style={{ backgroundColor: t.color }} />
                {t.label}
              </div>
            ))}
          </div>
        </div>

      </main>

      {/* ── Feature strip ─────────────────────────────────────────── */}
      <footer className={`relative z-10 border-t border-zinc-900 transition-all duration-700 delay-500 ${mounted ? 'opacity-100' : 'opacity-0'}`}>
        <div className="flex flex-wrap justify-center gap-x-10 gap-y-3 px-8 py-5">
          {[
            { icon: '🤖', text: 'Mask2Former · 56.1 mIoU' },
            { icon: '✨', text: 'Specular + shadow transfer' },
            { icon: '🎲', text: 'Per-tile variation' },
            { icon: '⚡', text: 'Pre-computed · zero wait' },
            { icon: '🔄', text: 'Before / after compare' },
          ].map(f => (
            <div key={f.text} className="flex items-center gap-2 text-[11px] text-zinc-600">
              <span>{f.icon}</span>
              <span>{f.text}</span>
            </div>
          ))}
        </div>
      </footer>

      {/* ── CSS keyframes ─────────────────────────────────────────── */}
      <style>{`
        @keyframes drift1 {
          from { transform: translate(0%, 0%) scale(1); }
          to   { transform: translate(5%, 8%) scale(1.1); }
        }
        @keyframes drift2 {
          from { transform: translate(0%, 0%) scale(1); }
          to   { transform: translate(-6%, -5%) scale(1.08); }
        }
        @keyframes drift3 {
          from { transform: translate(0%, 0%) scale(1); }
          to   { transform: translate(8%, -10%) scale(0.95); }
        }
      `}</style>
    </div>
  );
}
