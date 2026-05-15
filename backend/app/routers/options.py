"""
Read-only endpoints that expose pre-generated panoramas and 2D rooms.
No runtime detection — all masks were generated offline.
"""
from __future__ import annotations

import json
from fastapi import APIRouter, HTTPException
from app.config import PANORAMA_DIR, ROOMS_DIR

router = APIRouter()


@router.get("/panoramas")
async def list_panoramas():
    path = PANORAMA_DIR / "panorama_manifest.json"
    if not path.exists():
        raise HTTPException(500, "Panorama manifest not found. Run predetect_samples.py first.")
    return json.loads(path.read_text())


@router.get("/rooms2d")
async def list_rooms2d():
    path = ROOMS_DIR / "manifest.json"
    if not path.exists():
        raise HTTPException(500, "Room manifest not found. Run predetect_rooms2d.py first.")
    return json.loads(path.read_text())
