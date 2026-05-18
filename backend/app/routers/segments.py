from __future__ import annotations

import io
import json
import time
import uuid

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel, Field

from typing import Literal
from app.config import ROOMS_DIR, PANORAMA_DIR
from app.models.schemas import SegmentRequest, SegmentResponse, LightmapRequest
from app.services.sam_service import sam_service
from app.services.lighting import extract_lightmap, extract_specular_map, extract_light_color

router = APIRouter()


# ── Interactive click-refinement ────────────────────────────────────────────

class RefineRequest(BaseModel):
    target_kind: Literal["room2d", "panorama"] = Field(
        "room2d", description="'room2d' for flat photo rooms, 'panorama' for 360° equirect"
    )
    target_id: str = Field(
        ..., description="Room id ('room_1') or panorama id ('pano_bathroom')"
    )
    surface_name: str = Field(..., description="'floor' / 'wall' / 'wall_0' / 'ceiling'")
    positive_points: list[list[float]] = Field(
        default_factory=list,
        description="[[x, y], ...] image-pixel coords that ARE on this surface",
    )
    negative_points: list[list[float]] = Field(
        default_factory=list,
        description="[[x, y], ...] image-pixel coords that ARE NOT on this surface",
    )
    apply_matting: bool = True


class RefineResponse(BaseModel):
    mask_url: str
    width: int
    height: int


def _resolve_refine_paths(kind: str, target_id: str, surface_name: str):
    """Return (image_path, mask_path, static_url_base) for the target."""
    if kind == "room2d":
        # Room images live as room_<n>.jpg, masks as room_<n>_mask_<surface>.png
        img_candidates = list(ROOMS_DIR.glob(f"{target_id}.*"))
        img_path = next((p for p in img_candidates if p.suffix.lower() in (".jpg", ".jpeg", ".png")), None)
        if img_path is None:
            raise HTTPException(404, f"Room image not found for {target_id}")
        mask_path = ROOMS_DIR / f"{target_id}_mask_{surface_name}.png"
        static_url = f"/static/rooms/{mask_path.name}"
        return img_path, mask_path, static_url

    # Panorama: image at assets/panorama/cache_<id>/room_panorama.jpg
    cache_dir = PANORAMA_DIR / f"cache_{target_id}"
    if not cache_dir.exists():
        raise HTTPException(404, f"Panorama cache dir not found: {cache_dir.name}")
    img_path = cache_dir / "room_panorama.jpg"
    if not img_path.exists():
        raise HTTPException(404, f"Panorama image not found in {cache_dir.name}")
    mask_path = cache_dir / f"mask_{surface_name}.png"
    static_url = f"/static/{target_id}/{mask_path.name}"
    return img_path, mask_path, static_url


@router.post("/refine", response_model=RefineResponse)
async def refine_with_clicks(req: RefineRequest):
    """Interactively refine an existing surface mask with point clicks.

    The user clicks (+) on pixels that belong to the surface and (-) on
    pixels that don't; SAM2 produces a new mask using the existing mask's
    bounding box as anchor. ViTMatte (when enabled) is then applied for a
    clean alpha boundary. The on-disk mask is overwritten and a cache-busted
    URL is returned for the frontend to reload.

    Works for both 2D-room and panorama surfaces. For panoramas the mask
    is a ray-cast geometric mask normally — refining it here lets the user
    correct semantic-carving artifacts (e.g. furniture that wasn't carved
    out cleanly).
    """
    if not (req.positive_points or req.negative_points):
        raise HTTPException(400, "Provide at least one positive or negative point")

    img_path, mask_path, static_url = _resolve_refine_paths(
        req.target_kind, req.target_id, req.surface_name
    )

    image_bgr = cv2.imread(str(img_path))
    if image_bgr is None:
        raise HTTPException(500, f"Failed to read image: {img_path}")
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    H, W = image.shape[:2]

    if mask_path.exists():
        current = np.array(Image.open(mask_path).convert("L"))
        if current.shape != (H, W):
            current = cv2.resize(current, (W, H), interpolation=cv2.INTER_NEAREST)
        current_binary = current > 128
    else:
        current_binary = None

    new_mask = sam_service.refine_with_clicks(
        image, current_binary, req.positive_points, req.negative_points,
    )

    out_uint8 = (new_mask.astype(np.uint8) * 255)

    if req.apply_matting:
        try:
            from app.services.matting_service import compute_alpha_matte
            alpha = compute_alpha_matte(image, out_uint8)
            if alpha is not None:
                out_uint8 = alpha
        except Exception as exc:
            print(f"[refine] matting skipped: {exc}")

    Image.fromarray(out_uint8, mode="L").save(mask_path, optimize=True)

    return RefineResponse(
        mask_url=f"{static_url}?t={int(time.time())}",
        width=W,
        height=H,
    )

# In-memory mask store (POC only — no persistence needed)
_mask_store: dict[str, np.ndarray] = {}


def _load_room_image(room_id: str) -> np.ndarray:
    """Load a room image as RGB numpy array."""
    for p in ROOMS_DIR.iterdir():
        if p.stem == room_id:
            img = cv2.imread(str(p))
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    raise HTTPException(404, "Room not found")


def _mask_to_png_bytes(mask: np.ndarray) -> bytes:
    """Convert a boolean or uint8 HW mask to a PNG byte buffer."""
    if mask.dtype == bool:
        img = Image.fromarray((mask.astype(np.uint8) * 255))
    else:
        img = Image.fromarray(mask)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@router.post("/detect", response_model=SegmentResponse)
async def detect_surface(req: SegmentRequest):
    image = _load_room_image(req.room_id)
    mask, score, bbox = sam_service.predict(image, req.points, req.labels)

    mask_id = uuid.uuid4().hex[:12]
    _mask_store[mask_id] = mask

    mask_url = f"/api/segments/mask/{mask_id}"
    return SegmentResponse(mask_url=mask_url, score=score, bbox=bbox)


@router.get("/mask/{mask_id}")
async def get_mask(mask_id: str):
    mask = _mask_store.get(mask_id)
    if mask is None:
        raise HTTPException(404, "Mask not found")
    png_bytes = _mask_to_png_bytes(mask)
    return StreamingResponse(io.BytesIO(png_bytes), media_type="image/png")


@router.post("/lightmap")
async def get_lightmap(req: LightmapRequest):
    image = _load_room_image(req.room_id)

    mask_id = req.mask_url.split("/")[-1]
    mask = _mask_store.get(mask_id)
    if mask is None:
        raise HTTPException(404, "Mask not found — detect surface first")

    lightmap = extract_lightmap(image, mask)

    buf = io.BytesIO()
    Image.fromarray(lightmap).save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


@router.post("/lightmap/full")
async def get_full_lighting(req: LightmapRequest):
    """
    Returns a JSON envelope with:
      lightmap_url  – multi-scale Retinex illumination PNG (base64-embedded)
      specular_url  – specular highlight mask PNG
      light_color   – [r, g, b] cast multipliers (e.g. [1.08, 1.0, 0.85] warm)
    """
    image = _load_room_image(req.room_id)

    mask_id = req.mask_url.split("/")[-1]
    mask = _mask_store.get(mask_id)
    if mask is None:
        raise HTTPException(404, "Mask not found — detect surface first")

    lightmap = extract_lightmap(image, mask)
    specular = extract_specular_map(image, mask)
    light_color = extract_light_color(image, mask)

    def to_b64_png(arr: np.ndarray) -> str:
        import base64
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return JSONResponse({
        "lightmap": to_b64_png(lightmap),
        "specular": to_b64_png(specular),
        "light_color": list(light_color),
    })


@router.post("/auto")
async def auto_detect_surfaces(room_id: str):
    """
    Run SAM automatic mask generation to discover all distinct surface regions
    in the room image without requiring user clicks.

    Returns a list of masks with their bounding boxes and confidence scores.
    Best for quickly getting floor / wall / ceiling candidates.

    Falls back to 3 rectangular regions (floor strip, wall strip, ceiling strip)
    when SAM is not installed.
    """
    image = _load_room_image(room_id)
    h, w = image.shape[:2]

    try:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore
        if sam_service._predictor is None:
            raise ImportError("SAM not loaded")

        gen = SAM2AutomaticMaskGenerator(
            model=sam_service._predictor.model,
            points_per_side=24,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.90,
            min_mask_region_area=int(h * w * 0.01),  # ignore tiny masks < 1 % of image
        )
        import torch
        with torch.inference_mode():
            masks_data = gen.generate(image)

        results = []
        for i, m in enumerate(sorted(masks_data, key=lambda x: -x["area"])[:12]):
            mask_arr = m["segmentation"].astype(bool)
            mask_id = uuid.uuid4().hex[:12]
            _mask_store[mask_id] = mask_arr
            ys, xs = np.where(mask_arr)
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            results.append({
                "mask_id": mask_id,
                "mask_url": f"/api/segments/mask/{mask_id}",
                "score": float(m["predicted_iou"]),
                "area_fraction": float(m["area"]) / (h * w),
                "bbox": bbox,
            })
        return JSONResponse({"mode": "sam_auto", "masks": results})

    except Exception:
        # Fallback: return 3 hardcoded horizontal strips
        fallback = []
        regions = [
            ("ceiling_strip", 0, h // 5),
            ("wall_strip", h // 5, h * 3 // 4),
            ("floor_strip", h * 3 // 4, h),
        ]
        for name, y0, y1 in regions:
            mask = np.zeros((h, w), dtype=bool)
            mask[y0:y1, :] = True
            mask_id = uuid.uuid4().hex[:12]
            _mask_store[mask_id] = mask
            fallback.append({
                "mask_id": mask_id,
                "mask_url": f"/api/segments/mask/{mask_id}",
                "score": 0.5,
                "area_fraction": (y1 - y0) / h,
                "bbox": [0, y0, w, y1],
                "hint": name,
            })
        return JSONResponse({"mode": "fallback_strips", "masks": fallback})


@router.post("/depth")
async def get_depth(req: LightmapRequest):
    """
    Run Depth Anything V2 on the room image and return JSON with:
      available   – bool (False if model not installed)
      depth       – base64 PNG of HW depth (grayscale, white=nearest)
      normals     – base64 PNG of HWC normal map
      ao          – base64 PNG of HW ambient occlusion (white=lit)
    """
    from app.services.depth_service import compute_depth_maps
    import base64

    image = _load_room_image(req.room_id)

    result = compute_depth_maps(image)

    if not result["available"]:
        return JSONResponse({"available": False})

    def to_b64_png(arr: np.ndarray) -> str:
        buf = io.BytesIO()
        if arr.ndim == 2:
            Image.fromarray(arr).save(buf, format="PNG")
        else:
            Image.fromarray(arr).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    depth_uint8 = (result["depth"] * 255).clip(0, 255).astype(np.uint8)

    return JSONResponse({
        "available": True,
        "depth": to_b64_png(depth_uint8),
        "normals": to_b64_png(result["normals"]),
        "ao": to_b64_png(result["ao"]),
    })
