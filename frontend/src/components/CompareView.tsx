import { useCallback, useEffect, useRef, useState } from 'react';

interface Props {
  originalUrl: string | null;
  compositeCanvas: HTMLCanvasElement | null;
}

export default function CompareView({ originalUrl, compositeCanvas }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState(50);
  const [dragging, setDragging] = useState(false);

  const move = useCallback((clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    setPos(Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100)));
  }, []);

  useEffect(() => {
    if (!dragging) return;
    const onMove = (e: MouseEvent | TouchEvent) => {
      const x = 'touches' in e ? e.touches[0].clientX : e.clientX;
      move(x);
    };
    const onUp = () => setDragging(false);
    window.addEventListener('mousemove', onMove);
    window.addEventListener('mouseup', onUp);
    window.addEventListener('touchmove', onMove as any);
    window.addEventListener('touchend', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('touchmove', onMove as any);
      window.removeEventListener('touchend', onUp);
    };
  }, [dragging, move]);

  if (!originalUrl || !compositeCanvas) {
    return (
      <div className="flex flex-col items-center justify-center h-full gap-3 text-zinc-600">
        <svg width="40" height="40" viewBox="0 0 40 40" fill="none">
          <rect x="4" y="8" width="15" height="24" rx="2" stroke="currentColor" strokeWidth="1.5"/>
          <rect x="21" y="8" width="15" height="24" rx="2" stroke="currentColor" strokeWidth="1.5"/>
          <line x1="20" y1="4" x2="20" y2="36" stroke="currentColor" strokeWidth="1.5" strokeDasharray="3 2"/>
        </svg>
        <p className="text-sm">Apply a tile to see before / after</p>
      </div>
    );
  }

  const afterUrl = compositeCanvas.toDataURL('image/jpeg', 0.92);

  return (
    <div
      ref={containerRef}
      className="relative w-full h-full overflow-hidden select-none cursor-col-resize"
      onMouseDown={e => { setDragging(true); move(e.clientX); }}
      onTouchStart={e => { setDragging(true); move(e.touches[0].clientX); }}
    >
      {/* After (composite) full-width base */}
      <img src={afterUrl} alt="After" className="absolute inset-0 w-full h-full object-contain" />

      {/* Before (original) clipped left */}
      <div
        className="absolute inset-0 overflow-hidden"
        style={{ width: `${pos}%` }}
      >
        <img
          src={originalUrl}
          alt="Before"
          className="h-full object-contain"
          style={{ width: containerRef.current?.clientWidth }}
        />
      </div>

      {/* Divider */}
      <div
        className="absolute top-0 bottom-0 w-px bg-white/90 shadow-[0_0_8px_rgba(255,255,255,0.6)] z-10"
        style={{ left: `${pos}%` }}
      >
        {/* Handle */}
        <div className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-9 h-9 rounded-full bg-white shadow-xl flex items-center justify-center cursor-col-resize">
          <svg width="14" height="14" viewBox="0 0 14 14" fill="none">
            <path d="M4 2L1 7l3 5M10 2l3 5-3 5" stroke="#18181b" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round"/>
          </svg>
        </div>
      </div>

      {/* Labels */}
      <div className="absolute top-3 left-3 bg-black/60 backdrop-blur-sm text-white text-[10px] font-medium px-2.5 py-1 rounded-full pointer-events-none">
        Before
      </div>
      <div className="absolute top-3 right-3 bg-black/60 backdrop-blur-sm text-white text-[10px] font-medium px-2.5 py-1 rounded-full pointer-events-none">
        After
      </div>
    </div>
  );
}
