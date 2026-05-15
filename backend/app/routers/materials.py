from __future__ import annotations

import json
from fastapi import APIRouter, HTTPException

from app.config import TEXTURES_DIR
from app.models.schemas import MaterialInfo, MaterialListResponse

router = APIRouter()

_CATALOG_PATH = TEXTURES_DIR / "catalog.json"


def _load_catalog() -> list[MaterialInfo]:
    """
    Primary: read catalog.json written by download_textures.py — contains
    real-world tiles with proper categories and dimensions.

    Fallback: scan the textures directory for any image files that aren't in
    the catalog (backward-compatible with the old placeholder textures).
    """
    materials: list[MaterialInfo] = []
    seen_ids: set[str] = set()

    if _CATALOG_PATH.exists():
        try:
            entries = json.loads(_CATALOG_PATH.read_text())
            for e in entries:
                tex_path = TEXTURES_DIR / f"{e['id']}.jpg"
                if not tex_path.exists():
                    # Try other extensions
                    for ext in (".png", ".webp", ".jpeg"):
                        alt = TEXTURES_DIR / f"{e['id']}{ext}"
                        if alt.exists():
                            tex_path = alt
                            break
                    else:
                        continue  # file missing, skip
                materials.append(MaterialInfo(
                    id=e["id"],
                    name=e["name"],
                    category=e.get("category", "all"),
                    width_mm=float(e.get("width_mm", 300)),
                    height_mm=float(e.get("height_mm", 300)),
                    thumbnail_url=e["thumbnail_url"],
                    texture_url=e["texture_url"],
                    roughness=float(e.get("roughness", 0.5)),
                    shininess=str(e.get("shininess", "satin")),
                ))
                seen_ids.add(e["id"])
        except (json.JSONDecodeError, KeyError):
            pass  # fall through to directory scan

    # Fallback: pick up any images not listed in the catalog
    for p in sorted(TEXTURES_DIR.iterdir()):
        if p.stem in seen_ids or p.name == "catalog.json":
            continue
        if p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        materials.append(MaterialInfo(
            id=p.stem,
            name=p.stem.replace("_", " ").replace("-", " ").title(),
            category="all",
            width_mm=300,
            height_mm=300,
            thumbnail_url=f"/static/textures/{p.name}",
            texture_url=f"/static/textures/{p.name}",
        ))

    return materials


@router.get("", response_model=MaterialListResponse)
async def list_materials():
    return MaterialListResponse(materials=_load_catalog())


@router.get("/{material_id}", response_model=MaterialInfo)
async def get_material(material_id: str):
    for m in _load_catalog():
        if m.id == material_id:
            return m
    raise HTTPException(404, "Material not found")
