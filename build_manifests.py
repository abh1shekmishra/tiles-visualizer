#!/usr/bin/env python3
"""Rebuild both manifests from detected caches. Run after predetect scripts finish."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
PANO_DIR = os.path.join(HERE, "assets", "panorama")

PANOS = [
    ("pano_bathroom", "cache_pano_bathroom", "Bathroom"),
    ("pano_bedroom",  "cache_pano_bedroom",  "Bedroom"),
    ("pano_living",   "cache_pano_living",   "Living Room"),
    ("pano_lounge",   "cache_pano_lounge",   "Lounge"),
    ("pano_sunlit",   "cache_pano_sunlit",   "Sunlit Room"),
]

print("Building panorama manifest...")
manifest = {"panoramas": []}
for pid, subdir, label in PANOS:
    cache = os.path.join(PANO_DIR, subdir)
    layout_path = os.path.join(cache, "layout.json")
    if not os.path.isfile(layout_path):
        print(f"  SKIP {label} — no layout.json yet")
        continue
    layout = json.loads(open(layout_path).read())
    masks = sorted([f for f in os.listdir(cache) if f.startswith("mask_") and f.endswith(".png")])
    surfaces = []
    for m in masks:
        name = m.replace("mask_","").replace(".png","")
        lbl = {"floor":"Floor","ceiling":"Ceiling"}.get(name,
            f"Wall {int(name.split('_')[1])+1}" if name.startswith("wall_") else name.title())
        surfaces.append({"name":name,"label":lbl,"mask_url":f"/static/{pid}/{m}"})
    manifest["panoramas"].append({
        "id": pid, "label": label,
        "image_url": f"/static/{pid}/room_panorama.jpg",
        "thumbnail_url": f"/static/{pid}/room_panorama.jpg",
        "surfaces": surfaces,
        "layout": {
            "width_m": layout.get("width_m"), "depth_m": layout.get("depth_m"),
            "height_m": layout.get("height_m"),
            "camera_height_m": layout.get("camera_height_m", 1.6),
            "floor_polygon_m": layout.get("floor_polygon_m"),
            "rotation_rad": layout.get("rotation_rad"),
            "num_walls": layout.get("num_walls"),
        }
    })
    print(f"  {label}: {len(surfaces)} surfaces")

out = os.path.join(PANO_DIR, "panorama_manifest.json")
with open(out, "w") as f: json.dump(manifest, f, indent=2)
print(f"Panorama manifest saved ({len(manifest['panoramas'])} rooms)\n")

print("Rooms manifest already built by predetect_rooms2d.py")
rooms_manifest = os.path.join(HERE, "assets", "rooms", "manifest.json")
if os.path.exists(rooms_manifest):
    d = json.loads(open(rooms_manifest).read())
    for r in d.get("rooms", []):
        print(f"  {r['label']}: {[s['name'] for s in r['surfaces']]}")
