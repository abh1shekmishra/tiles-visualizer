#!/usr/bin/env python3
"""
Build the tile catalog. For each entry we try AmbientCG (CC0 real photographic
PBR materials); if the network grab fails we fall back to a procedurally
generated solid-color paint texture so every catalog slot is guaranteed to
have a usable JPG.

Goal: 30 floor + 30 wall + 30 ceiling options. We seed ~35 per category to
absorb a few download failures.

Run:  python download_textures.py
"""

import io
import json
import os
import urllib.request
import zipfile
from dataclasses import dataclass, asdict
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTURES_DIR = os.path.join(HERE, "assets", "textures")
CATALOG_PATH = os.path.join(TEXTURES_DIR, "catalog.json")

os.makedirs(TEXTURES_DIR, exist_ok=True)


@dataclass
class Tile:
    id: str
    name: str
    category: str          # floor | wall | ceiling
    width_mm: int
    height_mm: int
    roughness: float        # 0=mirror, 1=matte
    shininess: str          # glossy | satin | matte
    # exactly one of these:
    asset: Optional[str] = None        # AmbientCG asset id (e.g. "Marble021")
    paint_rgb: Optional[Tuple[int, int, int]] = None   # procedural fallback

    def file_name(self) -> str:
        return f"{self.id}.jpg"


# ── Shininess ↔ roughness helpers ────────────────────────────────────────
GLOSSY  = ("glossy", 0.08)
SATIN_S = ("satin",  0.35)
SATIN_M = ("satin",  0.50)
MATTE   = ("matte",  0.85)


def t(category, sub, idx, size_mm, finish, asset=None, paint=None, name=None) -> Tile:
    shininess, roughness = finish
    tid = f"{category}_{sub}_{idx:02d}"
    return Tile(
        id=tid,
        name=name or f"{sub.replace('_',' ').title()} {idx}",
        category=category,
        width_mm=size_mm[0],
        height_mm=size_mm[1],
        roughness=roughness,
        shininess=shininess,
        asset=asset,
        paint_rgb=paint,
    )


# ─────────────────────────────────────────────────────────────────────────
# FLOOR — 35 entries
# ─────────────────────────────────────────────────────────────────────────
FLOOR = [
    # Marble (glossy, large format)
    t("floor","marble", 1, (600,600), GLOSSY,  asset="Marble021",      name="White Marble"),
    t("floor","marble", 2, (600,600), GLOSSY,  asset="Marble012",      name="Veined Grey Marble"),
    t("floor","marble", 3, (600,600), GLOSSY,  asset="Marble016",      name="Black Marble"),
    t("floor","marble", 4, (600,600), GLOSSY,  asset="Marble008",      name="Cream Marble"),
    t("floor","marble", 5, (600,600), GLOSSY,  asset="Marble009",      name="Calacatta Gold"),
    t("floor","marble", 6, (600,600), GLOSSY,  asset="Marble023",      name="Statuario Marble"),
    t("floor","marble", 7, (600,600), GLOSSY,  asset="Marble006",      name="Carrara Marble"),
    t("floor","onyx",   1, (600,600), GLOSSY,  asset="Onyx015",        name="White Onyx"),

    # Travertine & limestone (satin)
    t("floor","travertine", 1, (600,600), SATIN_S, asset="Travertine009", name="Light Travertine"),
    t("floor","travertine", 2, (600,600), SATIN_S, asset="Travertine001", name="Warm Travertine"),
    t("floor","travertine", 3, (600,600), SATIN_M, asset="Travertine014", name="Grey Travertine"),
    t("floor","travertine", 4, (600,600), SATIN_M, asset="Travertine006", name="Honed Travertine"),
    t("floor","limestone",  1, (600,600), SATIN_M, asset="Limestone001",  name="Cream Limestone"),

    # Concrete (glossy → matte)
    t("floor","concrete", 1, (800,800), SATIN_S, asset="Concrete048", name="Polished Concrete"),
    t("floor","concrete", 2, (800,800), SATIN_M, asset="Concrete038", name="Industrial Concrete"),
    t("floor","concrete", 3, (800,800), MATTE,   asset="Concrete044", name="Rough Concrete"),

    # Porcelain & large-format
    t("floor","porcelain", 1, (800,800),   SATIN_S, asset="Porcelain001",  name="Large Porcelain"),
    t("floor","porcelain", 2, (1200,1200), SATIN_S, asset="Tiles108",     name="XL Porcelain Slab"),

    # Wood plank / parquet / herringbone
    t("floor","wood", 1, (190,1200), SATIN_M, asset="WoodFloor070", name="Light Oak Plank"),
    t("floor","wood", 2, (190,1200), SATIN_M, asset="WoodFloor037", name="Natural Oak"),
    t("floor","wood", 3, (190,1200), SATIN_M, asset="WoodFloor043", name="Walnut Plank"),
    t("floor","wood", 4, (190,1200), SATIN_M, asset="WoodFloor051", name="Smoked Oak"),
    t("floor","wood", 5, (150,900),  SATIN_M, asset="WoodFloor058", name="Herringbone Oak"),
    t("floor","wood", 6, (190,1200), SATIN_M, asset="WoodFloor045", name="Bleached Pine"),
    t("floor","wood", 7, (150,600),  SATIN_M, asset="WoodFloor007", name="Chevron Wood"),

    # Patterned & decorative tile
    t("floor","tile", 1, (300,300), GLOSSY,  asset="Tiles078",       name="Marble Tile"),
    t("floor","tile", 2, (200,200), MATTE,   asset="Tiles101",       name="Cement Tile"),
    t("floor","tile", 3, (115,200), SATIN_S, asset="Tiles074",       name="Hexagon Floor"),
    t("floor","tile", 4, (300,300), GLOSSY,  asset="GlazedTerracotta001", name="Glazed Terracotta"),

    # Stone — granite/slate/sandstone
    t("floor","granite", 1, (600,600), GLOSSY,  asset="Granite001",  name="Black Granite"),
    t("floor","granite", 2, (600,600), SATIN_S, asset="Granite004",  name="Pink Granite"),
    t("floor","slate",   1, (300,600), MATTE,   asset="Slate002",    name="Dark Slate"),
    t("floor","slate",   2, (300,600), SATIN_M, asset="Rock029",     name="Grey Stone"),

    # Industrial / matte
    t("floor","resin",   1, (1000,1000), GLOSSY, asset="Concrete050", name="Epoxy Resin"),
    t("floor","cork",    1, (300,300), MATTE,   asset="Cork002",     name="Cork Floor"),
]

# ─────────────────────────────────────────────────────────────────────────
# WALL — 35 entries (15 real tile/stone/brick + 20 paint colors)
# ─────────────────────────────────────────────────────────────────────────

# 20 modern interior paint colors — solid procedural fallback if AmbientCG
# doesn't have a matching PaintedPlaster asset.
PAINT_COLORS = [
    ("snow_white",       "Snow White",       (252, 250, 245)),
    ("warm_white",       "Warm White",       (244, 238, 225)),
    ("alabaster",        "Alabaster",        (235, 230, 215)),
    ("greige",           "Greige",           (205, 195, 180)),
    ("dove_grey",        "Dove Grey",        (188, 188, 182)),
    ("mist_blue",        "Mist Blue",        (190, 205, 215)),
    ("sage_green",       "Sage Green",       (158, 168, 142)),
    ("forest_green",     "Forest Green",     ( 70,  92,  72)),
    ("hague_blue",       "Hague Blue",       ( 48,  70,  88)),
    ("navy",             "Deep Navy",        ( 30,  44,  68)),
    ("charcoal",         "Charcoal",         ( 58,  58,  58)),
    ("ink_black",        "Inky Black",       ( 24,  24,  28)),
    ("terracotta",       "Terracotta",       (188, 110,  82)),
    ("blush_pink",       "Blush Pink",       (228, 200, 200)),
    ("mustard",          "Mustard",          (200, 165,  72)),
    ("ochre",            "Ochre",            (190, 140,  82)),
    ("clay",             "Clay",             (200, 175, 155)),
    ("olive",            "Olive Green",      (123, 130,  85)),
    ("plum",             "Plum",             (108,  72,  98)),
    ("teal",             "Deep Teal",        ( 38,  88,  92)),
]

WALL = []
# 15 real PBR walls
WALL += [
    t("wall","subway",  1, (75,150),  GLOSSY,  asset="Tiles036",  name="White Subway"),
    t("wall","subway",  2, (75,150),  GLOSSY,  asset="Tiles037",  name="Black Subway"),
    t("wall","subway",  3, (75,150),  GLOSSY,  asset="Tiles050",  name="Green Subway"),
    t("wall","ceramic", 1, (150,150), GLOSSY,  asset="Tiles133A", name="White Ceramic"),
    t("wall","ceramic", 2, (100,100), GLOSSY,  asset="Tiles132A", name="Pool Blue Ceramic"),
    t("wall","hex",     1, (100,115), SATIN_S, asset="Tiles071",  name="White Hexagon"),
    t("wall","hex",     2, (100,115), SATIN_S, asset="Tiles066",  name="Moroccan Hex"),
    t("wall","hex",     3, (100,115), SATIN_S, asset="Tiles069",  name="Blue Hex Mosaic"),
    t("wall","hex",     4, (100,115), SATIN_S, asset="Tiles065",  name="Orange Hex Mosaic"),
    t("wall","stone",   1, (300,300), MATTE,   asset="Tiles138",  name="Black Stone Wall"),
    t("wall","stone",   2, (300,300), MATTE,   asset="Rock030",   name="Limestone Wall"),
    t("wall","brick",   1, (215,65),  MATTE,   asset="Bricks097", name="Exposed Red Brick"),
    t("wall","brick",   2, (215,65),  MATTE,   asset="Bricks060", name="White Painted Brick"),
    t("wall","brick",   3, (215,65),  MATTE,   asset="Bricks051", name="Modern Brick"),
    t("wall","wood",    1, (150,2400),SATIN_M, asset="Wood048",   name="Wood Plank Wall"),
]
# 20 paint colors (procedural)
for slug, name, rgb in PAINT_COLORS:
    WALL.append(Tile(
        id=f"wall_paint_{slug}",
        name=f"{name} Paint",
        category="wall",
        width_mm=1000, height_mm=1000,
        roughness=0.85, shininess="matte",
        paint_rgb=rgb,
    ))

# ─────────────────────────────────────────────────────────────────────────
# CEILING — 30 entries (5 textured plaster/wood + 25 paint colors)
# ─────────────────────────────────────────────────────────────────────────
CEILING_PAINTS = [
    ("white",        "Bright White",     (250, 250, 250)),
    ("warm_white",   "Warm White",       (245, 240, 230)),
    ("cool_white",   "Cool White",       (240, 245, 250)),
    ("ivory",        "Ivory",            (240, 233, 215)),
    ("alabaster",    "Alabaster",        (235, 230, 218)),
    ("eggshell",     "Eggshell",         (228, 222, 205)),
    ("linen",        "Linen",            (220, 213, 195)),
    ("greige",       "Greige",           (208, 198, 184)),
    ("dove_grey",    "Dove Grey",        (190, 190, 188)),
    ("slate_grey",   "Slate Grey",       (148, 154, 158)),
    ("charcoal",     "Charcoal",         ( 70,  72,  76)),
    ("ink",          "Ink",              ( 28,  28,  32)),
    ("powder_blue",  "Powder Blue",      (208, 220, 232)),
    ("sky_blue",     "Sky Blue",         (180, 205, 225)),
    ("hague_blue",   "Hague Blue",       ( 60,  80,  98)),
    ("sage",         "Sage",             (175, 188, 162)),
    ("eucalyptus",   "Eucalyptus",       (148, 168, 142)),
    ("forest",       "Forest",           ( 78, 100,  78)),
    ("blush",        "Blush",            (232, 208, 208)),
    ("rose_dust",    "Rose Dust",        (210, 175, 175)),
    ("terracotta",   "Terracotta",       (190, 118,  88)),
    ("mustard",      "Mustard",          (200, 165,  78)),
    ("butter",       "Butter",           (238, 222, 168)),
    ("olive",        "Olive",            (128, 138,  90)),
    ("plum",         "Plum",             (118,  78, 102)),
]

CEILING = [
    t("ceiling","plaster", 1, (1000,1000), MATTE, asset="Plaster001",        name="White Plaster"),
    t("ceiling","plaster", 2, (1000,1000), MATTE, asset="Plaster002",        name="Rough Plaster"),
    t("ceiling","plaster", 3, (1000,1000), MATTE, asset="Plaster004",        name="Flat Plaster"),
    t("ceiling","plaster", 4, (1000,1000), MATTE, asset="PaintedPlaster017", name="Painted Smooth"),
    t("ceiling","wood",    1, (190,2400),  SATIN_M, asset="WoodFloor070",    name="Wood Plank Ceiling"),
]
for slug, name, rgb in CEILING_PAINTS:
    CEILING.append(Tile(
        id=f"ceiling_paint_{slug}",
        name=f"{name} Ceiling",
        category="ceiling",
        width_mm=1200, height_mm=1200,
        roughness=0.88, shininess="matte",
        paint_rgb=rgb,
    ))


CATALOG_SEEDS = FLOOR + WALL + CEILING


# ─────────────────────────────────────────────────────────────────────────
# Downloader + procedural fallback
# ─────────────────────────────────────────────────────────────────────────

def try_download_ambientcg(asset_id: str, dest_path: str) -> bool:
    url = f"https://ambientcg.com/get?file={asset_id}_1K-JPG.zip"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "tiles-visualizer/1.0"})
        data = urllib.request.urlopen(req, timeout=60).read()
    except Exception as e:
        print(f"      DOWNLOAD FAILED ({asset_id}): {e}")
        return False
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
            candidates = [n for n in names if f"{asset_id}_1K_Color" in n and n.endswith(".jpg")]
            if not candidates:
                candidates = [n for n in names if ("Color" in n or "Diffuse" in n) and n.endswith(".jpg")]
            if not candidates:
                print(f"      no color map in zip ({asset_id})")
                return False
            zf.extract(candidates[0], TEXTURES_DIR)
            extracted = os.path.join(TEXTURES_DIR, candidates[0])
            os.replace(extracted, dest_path)
            # Clean any folder pip extract may have created
            inner_dir = os.path.dirname(os.path.join(TEXTURES_DIR, candidates[0]))
            if inner_dir and inner_dir != TEXTURES_DIR and os.path.isdir(inner_dir):
                try:
                    os.rmdir(inner_dir)
                except OSError:
                    pass
    except Exception as e:
        print(f"      EXTRACT FAILED ({asset_id}): {e}")
        return False
    return True


def generate_procedural_paint(rgb: Tuple[int, int, int], dest_path: str, size: int = 512):
    """Subtle paint-roller texture: base RGB + low-amplitude noise + tiny
    streaks. Looks like a flat painted wall, tiles cleanly."""
    base = np.zeros((size, size, 3), np.int16) + np.array(rgb, np.int16)
    noise = (np.random.randn(size, size, 1) * 4).astype(np.int16)
    # Faint horizontal streak pattern for paint-roller feel
    streak = np.sin(np.arange(size) / 1.7).reshape(-1, 1, 1) * 2
    img = np.clip(base + noise + streak, 0, 255).astype(np.uint8)
    pil = Image.fromarray(img)
    pil = pil.filter(ImageFilter.GaussianBlur(radius=0.6))
    pil.save(dest_path, quality=88, optimize=True)


def fetch_or_generate(tile: Tile) -> bool:
    dest = os.path.join(TEXTURES_DIR, tile.file_name())
    if tile.asset:
        print(f"  fetch {tile.asset:25s} -> {tile.id}")
        if try_download_ambientcg(tile.asset, dest):
            return True
        # AmbientCG failed → procedural fallback if we have a fallback color
        if tile.paint_rgb is None:
            # Pick a sensible fallback color from category
            tile = Tile(**{**asdict(tile), "paint_rgb": (200, 195, 188)})
    if tile.paint_rgb is not None:
        print(f"  paint {tile.paint_rgb}  -> {tile.id}")
        generate_procedural_paint(tile.paint_rgb, dest)
        return True
    return False


def main():
    print(f"Targeting {len(CATALOG_SEEDS)} tiles "
          f"(floor={len(FLOOR)}, wall={len(WALL)}, ceiling={len(CEILING)})\n")

    successful: list[Tile] = []
    for tile in CATALOG_SEEDS:
        if fetch_or_generate(tile):
            successful.append(tile)

    # Build catalog json (drop the asset/paint_rgb fields)
    catalog = []
    for t_ in successful:
        catalog.append({
            "id": t_.id,
            "name": t_.name,
            "category": t_.category,
            "width_mm": t_.width_mm,
            "height_mm": t_.height_mm,
            "thumbnail_url": f"/static/textures/{t_.file_name()}",
            "texture_url":   f"/static/textures/{t_.file_name()}",
            "roughness": t_.roughness,
            "shininess": t_.shininess,
        })

    with open(CATALOG_PATH, "w") as f:
        json.dump(catalog, f, indent=2)

    from collections import Counter
    cats = Counter(c["category"] for c in catalog)
    print(f"\nCatalog saved: {CATALOG_PATH}")
    print(f"  Total: {len(catalog)}")
    for k in ("floor", "wall", "ceiling"):
        print(f"  {k}: {cats[k]}")


if __name__ == "__main__":
    main()
