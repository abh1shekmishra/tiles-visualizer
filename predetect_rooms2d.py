#!/usr/bin/env python3
"""
Pre-generate floor / wall / ceiling masks for the 3 demo 2D room images.
Run once — masks are saved alongside the images and served statically.
  python predetect_rooms2d.py
"""
import json, os, sys, time
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "backend"))
ROOMS_DIR = os.path.join(HERE, "assets", "rooms")

ROOMS = [
    {"id": "room_1", "file": "room_1.jpg", "label": "Modern Living Room"},
    {"id": "room_2", "file": "room_2.jpg", "label": "Bedroom"},
    {"id": "room_3", "file": "room_3.jpg", "label": "Bathroom"},
    {"id": "room_4", "file": "room_4.jpg", "label": "Kitchen"},
    {"id": "room_5", "file": "room_5.jpg", "label": "Dining Room"},
]


def segment_room(img_path: str) -> dict[str, np.ndarray]:
    """
    Best-effort surface segmentation with GrabCut edge refinement.

    Step 1: Grounded-SAM2 (if available) or Mask2Former swin-large.
    Step 2: GrabCut boundary refinement — snaps Mask2Former's blurry
            boundaries to actual colour edges in the image.
    Step 3: Morphological cleanup (close holes, remove specks).
    """
    img = np.array(Image.open(img_path).convert("RGB"))

    from app.services.grounded_sam_service import segment_surfaces_with_fallback
    from app.services.segmentation_refine import refine_mask

    masks = segment_surfaces_with_fallback(img, ["floor", "wall", "ceiling"])

    refined = {}
    for name, mask in masks.items():
        print(f"      refining {name} mask with GrabCut…", flush=True)
        refined[name] = refine_mask(img, mask, use_grabcut=True)

    return refined


def main():
    manifest = {"rooms": []}

    for room in ROOMS:
        img_path = os.path.join(ROOMS_DIR, room["file"])
        if not os.path.isfile(img_path):
            print(f"  skip  {room['file']}  (not found)")
            continue

        # Check if already done
        floor_path = os.path.join(ROOMS_DIR, f"{room['id']}_mask_floor.png")
        if os.path.isfile(floor_path):
            print(f"  skip  {room['label']}  (already cached)")
        else:
            print(f"  processing {room['label']} ({room['file']})…", flush=True)
            t0 = time.perf_counter()
            masks = segment_room(img_path)
            for name, arr in masks.items():
                out = os.path.join(ROOMS_DIR, f"{room['id']}_mask_{name}.png")
                Image.fromarray(arr, mode="L").save(out, optimize=True)
            print(f"    done in {time.perf_counter()-t0:.1f}s")

        # Build surface list for manifest
        surfaces = []
        for name, label in [("floor","Floor"),("wall","Wall"),("ceiling","Ceiling")]:
            mask_file = f"{room['id']}_mask_{name}.png"
            if os.path.isfile(os.path.join(ROOMS_DIR, mask_file)):
                pct = int(
                    np.array(Image.open(os.path.join(ROOMS_DIR, mask_file))).mean()
                    / 255 * 100
                )
                if pct > 1:   # skip surfaces covering <1% of image
                    surfaces.append({
                        "name": name,
                        "label": label,
                        "mask_url": f"/static/rooms/{mask_file}",
                    })

        manifest["rooms"].append({
            "id": room["id"],
            "label": room["label"],
            "image_url": f"/static/rooms/{room['file']}",
            "thumbnail_url": f"/static/rooms/{room['file']}",
            "surfaces": surfaces,
        })

    manifest_path = os.path.join(ROOMS_DIR, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved: {manifest_path}")
    for r in manifest["rooms"]:
        print(f"  {r['label']:20s}  {len(r['surfaces'])} surfaces: {[s['name'] for s in r['surfaces']]}")


if __name__ == "__main__":
    main()
