#!/usr/bin/env python3
"""
Pre-detect layout for all panorama samples and cache the masks.
Run once so switching between panoramas in the UI is instant.

  python predetect_samples.py
"""

import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))

PANO_DIR = os.path.join(HERE, "assets", "panorama")
CKPT = os.path.join(HERE, "backend", "ckpt", "resnet50_rnn__st3d.pth")

# New diverse panorama set
SAMPLES = [
    ("cache_pano_bathroom", "Bathroom",    False),   # (cache_dir, label, needs_no_align)
    ("cache_pano_bedroom",  "Bedroom",     False),
    ("cache_pano_living",   "Living Room", False),
    ("cache_pano_lounge",   "Lounge",      False),
    ("cache_pano_sunlit",   "Sunlit Room", False),
]


def main():
    from app.services import layout_service

    if not os.path.isfile(CKPT):
        print(f"ERROR: checkpoint not found: {CKPT}")
        sys.exit(1)

    for cache_dir_name, label, no_align in SAMPLES:
        cache_dir = os.path.join(PANO_DIR, cache_dir_name)
        src = os.path.join(cache_dir, "room_panorama.jpg")

        if not os.path.isfile(src):
            print(f"  skip  {label}  (room_panorama.jpg not found in {cache_dir_name})")
            continue

        if os.path.isfile(os.path.join(cache_dir, "layout.json")):
            print(f"  skip  {label}  (already cached)")
            continue

        print(f"\n  Detecting: {label} ({cache_dir_name})")
        t0 = time.perf_counter()

        def progress(step: str, pct: int = 0):
            print(f"    [{pct:3d}%] {step}", flush=True)

        try:
            layout_service.detect_and_render(
                panorama_path=src,
                out_dir=cache_dir,
                ckpt_path=CKPT,
                align=not no_align,
                semantic_refine=True,
                progress_fn=progress,
            )
        except Exception as e:
            print(f"  ERROR on {label}: {e}")
            # Try without alignment as fallback
            if not no_align:
                print(f"  Retrying without VP alignment...")
                try:
                    layout_service.detect_and_render(
                        panorama_path=src,
                        out_dir=cache_dir,
                        ckpt_path=CKPT,
                        align=False,
                        semantic_refine=True,
                        progress_fn=progress,
                    )
                except Exception as e2:
                    print(f"  Still failed: {e2}")
                    continue

        elapsed = time.perf_counter() - t0
        print(f"  done in {elapsed:.0f}s  →  {cache_dir_name}/")

    print("\nAll panoramas processed.")


if __name__ == "__main__":
    main()
