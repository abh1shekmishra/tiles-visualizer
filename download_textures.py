#!/usr/bin/env python3
"""
Download 28 CC0 real-world tile textures from AmbientCG and build catalog.json.
Run once: python download_textures.py
"""

import io
import json
import os
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTURES_DIR = os.path.join(HERE, "assets", "textures")
CATALOG_PATH = os.path.join(TEXTURES_DIR, "catalog.json")

# fmt: off
CATALOG = [
    # ── FLOOR ────────────────────────────────────────────────────────────────
    {"id": "floor_marble_white",     "name": "White Marble",          "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Marble021"},
    {"id": "floor_marble_veined",    "name": "Veined Grey Marble",    "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Marble012"},
    {"id": "floor_marble_black",     "name": "Black Marble",          "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Marble016"},
    {"id": "floor_onyx",             "name": "White Onyx",            "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Onyx015"},
    {"id": "floor_marble_tile",      "name": "Marble Floor Tile",     "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Tiles078"},
    {"id": "floor_travertine_light", "name": "Light Travertine",      "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Travertine009"},
    {"id": "floor_travertine_warm",  "name": "Warm Travertine",       "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Travertine001"},
    {"id": "floor_travertine_grey",  "name": "Grey Travertine",       "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Travertine014"},
    {"id": "floor_concrete",         "name": "Polished Concrete",     "category": "floor",   "width_mm": 600,  "height_mm": 600,  "asset": "Concrete048"},
    {"id": "floor_porcelain_large",  "name": "Large Format Porcelain","category": "floor",   "width_mm": 800,  "height_mm": 800,  "asset": "Porcelain001"},
    {"id": "floor_wood_plank",       "name": "Wood-Look Plank",       "category": "floor",   "width_mm": 190,  "height_mm": 1200, "asset": "WoodFloor070"},
    {"id": "floor_terracotta",       "name": "Glazed Terracotta",     "category": "floor",   "width_mm": 300,  "height_mm": 300,  "asset": "GlazedTerracotta001"},
    # ── WALL ─────────────────────────────────────────────────────────────────
    {"id": "wall_subway_white",      "name": "White Subway",          "category": "wall",    "width_mm": 75,   "height_mm": 150,  "asset": "Tiles036"},
    {"id": "wall_ceramic_white",     "name": "White Ceramic",         "category": "wall",    "width_mm": 150,  "height_mm": 150,  "asset": "Tiles133A"},
    {"id": "wall_ceramic_blue",      "name": "Pool Blue Ceramic",     "category": "wall",    "width_mm": 100,  "height_mm": 100,  "asset": "Tiles132A"},
    {"id": "wall_stone_black",       "name": "Black Stone Wall",      "category": "wall",    "width_mm": 300,  "height_mm": 300,  "asset": "Tiles138"},
    {"id": "wall_porcelain",         "name": "Matte Porcelain Panel", "category": "wall",    "width_mm": 300,  "height_mm": 600,  "asset": "Porcelain002"},
    {"id": "wall_hex_white",         "name": "White Hexagon",         "category": "wall",    "width_mm": 100,  "height_mm": 115,  "asset": "Tiles071"},
    {"id": "wall_hex_brown",         "name": "Moroccan Hex",          "category": "wall",    "width_mm": 100,  "height_mm": 115,  "asset": "Tiles066"},
    {"id": "wall_hex_blue",          "name": "Blue Hex Mosaic",       "category": "wall",    "width_mm": 100,  "height_mm": 115,  "asset": "Tiles069"},
    {"id": "wall_hex_orange",        "name": "Orange Hex Mosaic",     "category": "wall",    "width_mm": 100,  "height_mm": 115,  "asset": "Tiles065"},
    {"id": "wall_brick_red",         "name": "Exposed Brick",         "category": "wall",    "width_mm": 215,  "height_mm": 65,   "asset": "Bricks097"},
    {"id": "wall_brick_white",       "name": "White Painted Brick",   "category": "wall",    "width_mm": 215,  "height_mm": 65,   "asset": "Bricks060"},
    {"id": "wall_brick_modern",      "name": "Modern Red Brick",      "category": "wall",    "width_mm": 215,  "height_mm": 65,   "asset": "Bricks051"},
    # ── CEILING ──────────────────────────────────────────────────────────────
    {"id": "ceiling_plaster_white",  "name": "White Plaster",         "category": "ceiling", "width_mm": 1000, "height_mm": 1000, "asset": "Plaster001"},
    {"id": "ceiling_plaster_rough",  "name": "Rough Plaster",         "category": "ceiling", "width_mm": 1000, "height_mm": 1000, "asset": "Plaster002"},
    {"id": "ceiling_painted",        "name": "Painted Smooth",        "category": "ceiling", "width_mm": 1000, "height_mm": 1000, "asset": "PaintedPlaster017"},
    {"id": "ceiling_plaster_flat",   "name": "Flat Plaster",          "category": "ceiling", "width_mm": 1000, "height_mm": 1000, "asset": "Plaster004"},
]
# fmt: on


def download_texture(item: dict) -> bool:
    asset_id = item["asset"]
    dest = os.path.join(TEXTURES_DIR, f"{item['id']}.jpg")

    if os.path.exists(dest):
        print(f"  skip  {item['id']} (cached)")
        return True

    url = f"https://ambientcg.com/get?file={asset_id}_1K-JPG.zip"
    print(f"  fetch {asset_id:30s} → {item['id']}.jpg", end=" ", flush=True)

    try:
        req = urllib.request.Request(url, headers={"User-Agent": "tiles-visualizer/1.0"})
        data = urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:
        print(f"  DOWNLOAD FAILED: {e}")
        return False

    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            # Prefer exact Color map
            candidates = [n for n in names if f"{asset_id}_1K_Color" in n and n.endswith(".jpg")]
            if not candidates:
                # Fallback: any Color/Diffuse JPG
                candidates = [n for n in names if ("Color" in n or "Diffuse" in n) and n.endswith(".jpg")]
            if not candidates:
                candidates = [n for n in names if n.endswith(".jpg")]
            if not candidates:
                print(f"  NO JPG in zip ({names})")
                return False

            img_bytes = zf.read(candidates[0])
    except Exception as e:
        print(f"  EXTRACT FAILED: {e}")
        return False

    with open(dest, "wb") as f:
        f.write(img_bytes)
    print("ok")
    return True


def main():
    os.makedirs(TEXTURES_DIR, exist_ok=True)
    print(f"Downloading {len(CATALOG)} textures to {TEXTURES_DIR}/\n")

    ok, fail = 0, 0
    for item in CATALOG:
        if download_texture(item):
            ok += 1
        else:
            fail += 1
        time.sleep(0.15)  # gentle rate-limiting

    # Write catalog.json (only entries whose file was successfully downloaded)
    catalog_out = []
    for item in CATALOG:
        dest = os.path.join(TEXTURES_DIR, f"{item['id']}.jpg")
        if os.path.exists(dest):
            catalog_out.append({
                "id": item["id"],
                "name": item["name"],
                "category": item["category"],
                "width_mm": item["width_mm"],
                "height_mm": item["height_mm"],
                "thumbnail_url": f"/static/textures/{item['id']}.jpg",
                "texture_url": f"/static/textures/{item['id']}.jpg",
            })

    with open(CATALOG_PATH, "w") as f:
        json.dump(catalog_out, f, indent=2)

    print(f"\nDone — {ok} downloaded, {fail} failed")
    print(f"Catalog written: {CATALOG_PATH}  ({len(catalog_out)} entries)")


if __name__ == "__main__":
    main()
