"""Quick smoke test for LGT-Net layout service.

Loads the model, runs inference on the bathroom panorama, prints the
recovered floor polygon and room dimensions, and saves the debug masks.
Run with the venv python from the repo root:
    .venv\\Scripts\\python.exe test_lgt.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))

from app.services import layout_service

PANORAMA = os.path.join(HERE, "assets", "panorama", "cache_pano_bathroom", "room_panorama.jpg")
OUT_DIR = os.path.join(HERE, "assets", "panorama", "cache_pano_bathroom_test_lgt")

if not os.path.isfile(PANORAMA):
    print(f"ERROR: panorama not found: {PANORAMA}")
    sys.exit(1)

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Source panorama: {PANORAMA}")
print(f"Output dir:      {OUT_DIR}\n")

t0 = time.perf_counter()
result = layout_service.detect_and_render(
    panorama_path=PANORAMA,
    out_dir=OUT_DIR,
    align=True,
    semantic_refine=True,
    progress_fn=lambda step, pct: print(f"  [{pct:3d}%] {step}"),
    out_size=(2048, 1024),
)
dt = time.perf_counter() - t0

print(f"\nDone in {dt:.1f}s")
print(f"  Room dims: {result.width_m:.2f} m × {result.depth_m:.2f} m × {result.height_m:.2f} m")
print(f"  Rotation:  {result.rotation_rad:.3f} rad ({result.rotation_rad * 180 / 3.14159:.1f}°)")
print(f"  Walls:     {result.num_walls}")
print(f"  Floor polygon (x, z) m:")
for i, (x, z) in enumerate(result.floor_polygon_m):
    print(f"    {i}: ({x:+.3f}, {z:+.3f})")

masks_listed = [f for f in os.listdir(OUT_DIR) if f.endswith(".png")]
print(f"\n  Masks written: {sorted(masks_listed)}")
