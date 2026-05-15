#!/usr/bin/env python3
"""
CLI: detect room layout from a panorama and write masks + optional depth maps.

Usage
-----
  python backend/detect_layout.py [PANORAMA_PATH] [OPTIONS]

Defaults
--------
  PANORAMA_PATH  assets/panorama/room_panorama.jpg
  --out          assets/panorama/

Examples
--------
  # Quick run — geometry only, no semantic refine, no depth
  python backend/detect_layout.py --no-semantic --no-align

  # Full pipeline — semantic refinement + Depth Anything V2
  python backend/detect_layout.py --depth

  # Non-cuboid room (L-shaped etc.)
  python backend/detect_layout.py --no-cuboid

  # Custom panorama + high-res output
  python backend/detect_layout.py living_room.jpg --out ./out --width 8192 --height 4096
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


# ── helpers ──────────────────────────────────────────────────────────────────

def _tic() -> float:
    return time.perf_counter()


def _toc(t0: float) -> str:
    elapsed = time.perf_counter() - t0
    return f"{elapsed:.1f}s" if elapsed >= 1.0 else f"{elapsed*1000:.0f}ms"


def _step(msg: str) -> float:
    print(f"  ▸ {msg} ...", end=" ", flush=True)
    return _tic()


def _done(t0: float, extra: str = "") -> None:
    suffix = f"  ({extra})" if extra else ""
    print(f"done  [{_toc(t0)}]{suffix}")


def _header(msg: str) -> None:
    print(f"\n{'─'*55}")
    print(f"  {msg}")
    print(f"{'─'*55}")


def _files_written(out_dir: str) -> list[str]:
    """Return sorted list of files created/updated in out_dir."""
    paths = sorted(os.listdir(out_dir))
    return [p for p in paths if not p.startswith(".")]


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Detect room layout from an equirectangular panorama.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument(
        "panorama",
        nargs="?",
        default=os.path.join(ROOT, "assets", "panorama", "room_panorama.jpg"),
        help="Path to equirectangular panorama (JPG/PNG).",
    )
    ap.add_argument(
        "--out",
        default=os.path.join(ROOT, "assets", "panorama"),
        help="Output directory for masks, layout.json, and optional depth maps.",
    )
    ap.add_argument(
        "--ckpt",
        default=None,
        help="HorizonNet checkpoint path (default: auto-detect from config).",
    )
    ap.add_argument(
        "--camera-height",
        type=float,
        default=1.6,
        metavar="M",
        help="Camera height above floor in metres (default: 1.6).",
    )
    ap.add_argument(
        "--width",
        type=int,
        default=4096,
        help="Output mask width in pixels (default: 4096).",
    )
    ap.add_argument(
        "--height",
        type=int,
        default=2048,
        help="Output mask height in pixels (default: 2048).",
    )
    ap.add_argument(
        "--no-cuboid",
        action="store_true",
        help="Allow non-rectangular (general polygon) room layouts.",
    )
    ap.add_argument(
        "--no-align",
        action="store_true",
        help="Skip vanishing-point alignment (faster, less accurate).",
    )
    ap.add_argument(
        "--no-semantic",
        action="store_true",
        help="Skip SegFormer semantic refinement (faster, geometry-only masks).",
    )
    ap.add_argument(
        "--depth",
        action="store_true",
        help="Run Depth Anything V2 and write depth.png, normals.png, ao.png.",
    )
    ap.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress progress output; only print errors.",
    )
    args = ap.parse_args()

    log = (lambda *a, **k: None) if args.quiet else print

    # ── validate inputs ──────────────────────────────────────────────────────
    if not os.path.isfile(args.panorama):
        print(f"ERROR: panorama not found: {args.panorama}", file=sys.stderr)
        sys.exit(1)

    from app.services import layout_service

    ckpt = args.ckpt or layout_service.DEFAULT_CKPT
    if not os.path.isfile(ckpt):
        print(
            f"ERROR: HorizonNet checkpoint not found: {ckpt}\n"
            f"       Download it and place it at that path, or pass --ckpt <path>.",
            file=sys.stderr,
        )
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)

    _header("Tiles Visualizer — Layout Detection")
    log(f"  Panorama   : {args.panorama}")
    log(f"  Output     : {args.out}")
    log(f"  Mask size  : {args.width} × {args.height}")
    log(f"  Checkpoint : {ckpt}")
    log(f"  Options    : "
        f"{'no-cuboid ' if args.no_cuboid else ''}"
        f"{'no-align ' if args.no_align else ''}"
        f"{'no-semantic ' if args.no_semantic else ''}"
        f"{'depth ' if args.depth else ''}"
        or "  Options    : (defaults)")

    # ── step 1: VP-alignment ─────────────────────────────────────────────────
    total_t0 = _tic()

    if not args.no_align:
        import numpy as np
        from PIL import Image

        t = _step("VP-aligning panorama")
        src = np.array(Image.open(args.panorama).convert("RGB"))
        aligned = layout_service.align_panorama(src)
        Image.fromarray(aligned).save(args.panorama, quality=92)
        _done(t)
    else:
        log("  ▸ VP-alignment skipped")

    # ── step 2: HorizonNet corner detection ──────────────────────────────────
    t = _step("Running HorizonNet layout detection")
    cor_id, z0, z1 = layout_service.detect_corners(
        args.panorama, ckpt, force_cuboid=not args.no_cuboid
    )
    floor_polygon, room_height = layout_service.cor_id_to_layout(
        cor_id, args.camera_height
    )
    width_m, depth_m, rotation = layout_service._bbox_metrics(floor_polygon)
    _done(t, f"{len(floor_polygon)}-wall room")

    # ── step 3: ray-cast masks ───────────────────────────────────────────────
    t = _step("Ray-casting surface masks")
    masks = layout_service.render_masks(
        floor_polygon, room_height, args.camera_height, (args.width, args.height)
    )
    _done(t, f"{len(masks)} surfaces")

    # ── step 4: semantic refinement ──────────────────────────────────────────
    if not args.no_semantic:
        import numpy as np
        from PIL import Image

        t = _step("SegFormer semantic refinement (ADE20K b2)")
        try:
            from app.services import semantic_service as sem
            pano_rgb = np.array(
                Image.open(args.panorama).convert("RGB").resize(
                    (args.width, args.height), Image.BICUBIC
                )
            )
            semantic_ids = sem.segment_pano(pano_rgb)
            sem.save_debug_overlay(
                pano_rgb,
                semantic_ids,
                os.path.join(args.out, "debug_semantic.jpg"),
            )
            masks = layout_service._apply_semantic_refinement(masks, semantic_ids)
            _done(t)
        except Exception as exc:
            print(f"\n  ⚠  Semantic refinement skipped: {exc}")
    else:
        log("  ▸ Semantic refinement skipped")

    # ── step 5: save masks + layout.json ────────────────────────────────────
    t = _step("Saving masks and layout")
    import json
    from dataclasses import asdict
    from PIL import Image as PILImage

    for name, mask in masks.items():
        PILImage.fromarray(mask, mode="L").save(
            os.path.join(args.out, f"mask_{name}.png"), optimize=True
        )

    # Debug colour overlay
    import numpy as np
    colors = [(200,100,50),(50,100,200),(50,200,50),(200,200,50),(200,50,200),(50,200,200),(255,128,0),(0,255,128)]
    dbg = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    for idx, (name, mask) in enumerate(masks.items()):
        dbg[mask > 128] = colors[idx % len(colors)]
    PILImage.fromarray(dbg).save(os.path.join(args.out, "debug_masks.jpg"), quality=85)

    result = layout_service.LayoutResult(
        width_m=width_m,
        depth_m=depth_m,
        height_m=room_height,
        rotation_rad=rotation,
        floor_polygon_m=floor_polygon.tolist(),
        camera_height_m=args.camera_height,
        num_walls=len(floor_polygon),
    )
    layout_data = {
        **asdict(result),
        "horizonnet": {"z0": z0, "z1": z1, "cor_id": cor_id.tolist()},
    }
    with open(os.path.join(args.out, "layout.json"), "w") as f:
        json.dump(layout_data, f, indent=2)
    _done(t)

    # ── step 6: optional depth estimation ───────────────────────────────────
    if args.depth:
        t = _step("Depth Anything V2 — depth + normals + AO")
        try:
            from PIL import Image as PILImage
            import numpy as np
            from app.services.depth_service import compute_depth_maps

            pano_rgb = np.array(PILImage.open(args.panorama).convert("RGB"))
            depth_result = compute_depth_maps(pano_rgb)

            if depth_result["available"]:
                depth_u8 = (depth_result["depth"] * 255).clip(0, 255).astype(np.uint8)
                PILImage.fromarray(depth_u8).save(os.path.join(args.out, "depth.png"))
                PILImage.fromarray(depth_result["normals"]).save(os.path.join(args.out, "normals.png"))
                PILImage.fromarray(depth_result["ao"]).save(os.path.join(args.out, "ao.png"))
                _done(t)
            else:
                print(f"\n  ⚠  Depth model unavailable — install transformers>=4.40.0")
        except Exception as exc:
            print(f"\n  ⚠  Depth step failed: {exc}")
    else:
        log("  ▸ Depth estimation skipped  (pass --depth to enable)")

    # ── summary ──────────────────────────────────────────────────────────────
    total_time = _toc(total_t0)
    _header("Results")
    log(f"  Walls          : {result.num_walls}")
    log(f"  Room W × D × H : {result.width_m:.2f} m × {result.depth_m:.2f} m × {result.height_m:.2f} m")
    log(f"  Camera height  : {result.camera_height_m:.2f} m")
    log(f"  Rotation       : {result.rotation_rad:.3f} rad  ({result.rotation_rad * 57.2958:+.1f}°)")
    log(f"  Total time     : {total_time}")
    log(f"\n  Output files in  {args.out}/")
    for fname in _files_written(args.out):
        log(f"    {fname}")


if __name__ == "__main__":
    main()
