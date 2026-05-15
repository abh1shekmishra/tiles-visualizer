from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.config import PANORAMA_DIR

router = APIRouter()


# ── Pydantic models ────────────────────────────────────────────────────────────

class SurfaceMask(BaseModel):
    name: str
    label: str
    mask_url: str


class RoomDimensions(BaseModel):
    width_m: float
    depth_m: float
    height_m: float
    rotation_rad: float
    camera_height_m: float
    floor_polygon_m: list[list[float]]
    num_walls: int


class PanoramaInfo(BaseModel):
    panorama_url: str
    width: int
    height: int
    surfaces: list[SurfaceMask]
    dimensions: RoomDimensions | None = None


_KNOWN_LABELS = {
    "floor": "Floor",
    "ceiling": "Ceiling",
    "wall_north": "Back Wall",
    "wall_south": "Front Wall",
    "wall_east": "Right Wall",
    "wall_west": "Left Wall",
}


def _label_for(name: str) -> str:
    if name in _KNOWN_LABELS:
        return _KNOWN_LABELS[name]
    if name.startswith("wall_"):
        tail = name.split("_", 1)[1]
        try:
            return f"Wall {int(tail) + 1}"
        except ValueError:
            pass
    return name.replace("_", " ").title()


def _discover_surfaces() -> list[SurfaceMask]:
    surfaces: list[SurfaceMask] = []
    seen: set[str] = set()

    for name in ("floor", "ceiling"):
        if (PANORAMA_DIR / f"mask_{name}.png").exists():
            surfaces.append(SurfaceMask(
                name=name, label=_label_for(name),
                mask_url=f"/static/panorama/mask_{name}.png",
            ))
            seen.add(name)

    for p in sorted(PANORAMA_DIR.glob("mask_wall_*.png")):
        name = p.stem.removeprefix("mask_")
        if name in seen:
            continue
        surfaces.append(SurfaceMask(
            name=name, label=_label_for(name),
            mask_url=f"/static/panorama/mask_{name}.png",
        ))
        seen.add(name)

    return surfaces


def _load_dimensions() -> RoomDimensions | None:
    layout_path = PANORAMA_DIR / "layout.json"
    if not layout_path.exists():
        return None
    try:
        data = json.loads(layout_path.read_text())
        return RoomDimensions(
            width_m=float(data["width_m"]),
            depth_m=float(data["depth_m"]),
            height_m=float(data["height_m"]),
            rotation_rad=float(data["rotation_rad"]),
            camera_height_m=float(data.get("camera_height_m", 1.6)),
            floor_polygon_m=[[float(x), float(y)] for x, y in data["floor_polygon_m"]],
            num_walls=int(data["num_walls"]),
        )
    except (KeyError, ValueError, TypeError, json.JSONDecodeError):
        return None


def _build_info(pano_name: str = "room_panorama.jpg") -> PanoramaInfo:
    return PanoramaInfo(
        panorama_url=f"/static/panorama/{pano_name}",
        width=4096,
        height=2048,
        surfaces=_discover_surfaces(),
        dimensions=_load_dimensions(),
    )


# ── Simple in-memory job store ─────────────────────────────────────────────────

@dataclass
class DetectionJob:
    id: str
    status: str = "queued"   # queued | running | done | error
    step: str = "Queued…"
    pct: int = 0
    error: str = ""
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

_jobs: dict[str, DetectionJob] = {}


def _cleanup_old_jobs():
    """Keep at most 10 jobs; drop oldest finished ones."""
    finished = [j for j in _jobs.values() if j.status in ("done", "error")]
    finished.sort(key=lambda j: j.finished_at)
    for j in finished[:-5]:
        _jobs.pop(j.id, None)


# ── The actual sync detection (runs in a thread pool) ─────────────────────────

def _run_detection_sync(
    pano_path: str,
    camera_height_m: float,
    force_cuboid: bool,
    job: DetectionJob,
) -> None:
    """Blocking detection. Called via asyncio.to_thread — never call from async."""
    from app.services import layout_service

    def progress(step: str, pct: int = 0):
        job.step = step
        job.pct = pct

    job.status = "running"
    layout_service.detect_and_render(
        panorama_path=pano_path,
        out_dir=str(PANORAMA_DIR),
        camera_height_m=camera_height_m,
        force_cuboid=force_cuboid,
        progress_fn=progress,
    )


# ── Routes ─────────────────────────────────────────────────────────────────────

@router.get("", response_model=PanoramaInfo)
async def get_panorama():
    return _build_info()


class DetectLayoutRequest(BaseModel):
    panorama: str | None = None
    camera_height_m: float = 1.6
    force_cuboid: bool = True


@router.post("/detect")
async def detect_layout(req: DetectLayoutRequest | None = None):
    """
    Start layout detection in the background.
    Returns a job object immediately — poll /api/panorama/job/{id} for progress.
    When status == "done", call GET /api/panorama to get the updated surfaces.
    """
    req = req or DetectLayoutRequest()
    pano_name = req.panorama or "room_panorama.jpg"
    pano_path = PANORAMA_DIR / pano_name

    if not pano_path.exists():
        raise HTTPException(status_code=404, detail=f"Panorama not found: {pano_name}")

    try:
        from app.services import layout_service as _  # noqa: F401 — check importable
    except ImportError as e:
        raise HTTPException(status_code=500, detail=f"Layout service unavailable: {e}")

    # Clean up stale mask files from a previous run
    for old in PANORAMA_DIR.glob("mask_wall_*.png"):
        old.unlink(missing_ok=True)

    job = DetectionJob(id=uuid.uuid4().hex[:8])
    _jobs[job.id] = job
    _cleanup_old_jobs()

    async def _bg():
        try:
            await asyncio.to_thread(
                _run_detection_sync,
                str(pano_path),
                req.camera_height_m,
                req.force_cuboid,
                job,
            )
            job.status = "done"
            job.step = "Complete"
            job.pct = 100
        except Exception as exc:
            job.status = "error"
            job.error = str(exc)
            job.step = f"Failed: {exc}"
        finally:
            job.finished_at = time.time()

    asyncio.create_task(_bg())
    return _job_response(job)


@router.get("/job/{job_id}")
async def get_job(job_id: str):
    """Poll this endpoint while status is 'running'. When 'done', fetch GET /api/panorama."""
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    resp = _job_response(job)
    if job.status == "done":
        resp["panorama"] = _build_info().model_dump()
    return resp


def _job_response(job: DetectionJob) -> dict:
    return {
        "job_id": job.id,
        "status": job.status,
        "step": job.step,
        "pct": job.pct,
        "error": job.error,
        "elapsed_s": round(time.time() - job.started_at, 1),
    }


@router.post("/upload")
async def upload_panorama(file: UploadFile = File(...)):
    if file.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image type")

    dest = PANORAMA_DIR / "room_panorama.jpg"
    with dest.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    return await detect_layout(DetectLayoutRequest(panorama="room_panorama.jpg"))


# ── Sample / demo panorama management ─────────────────────────────────────────

_EXCLUDE = {"debug_masks.jpg", "debug_semantic.jpg", "room_panorama.jpg"}

_SAMPLE_LABELS = {
    "room_panorama_real_backup.jpg":      "Real Room (backup)",
    "room_panorama_synthetic_backup.jpg": "Synthetic Room",
    "room_panorama_full.jpg":             "Full-res Room",
}


def _cache_dir(filename: str):
    """Per-sample mask cache directory."""
    stem = filename.replace(".jpg", "").replace(".png", "")
    return PANORAMA_DIR / f"cache_{stem}"


def _list_sample_files() -> list[dict]:
    samples = []
    for p in sorted(PANORAMA_DIR.glob("*.jpg")):
        if p.name in _EXCLUDE:
            continue
        size_kb = int(p.stat().st_size / 1024)
        cached = (_cache_dir(p.name) / "layout.json").exists()
        samples.append({
            "name": p.name,
            "label": _SAMPLE_LABELS.get(p.name, p.stem.replace("_", " ").title()),
            "url": f"/static/panorama/{p.name}",
            "size_kb": size_kb,
            "cached": cached,
        })
    return samples


@router.get("/samples")
async def list_samples():
    return JSONResponse({"samples": _list_sample_files()})


@router.post("/activate/{filename}")
async def activate_sample(filename: str):
    """
    Activate a sample panorama.

    If pre-cached masks exist (from a previous detection run), they are copied
    instantly — no detection job needed.  Otherwise detection starts in the
    background and a job ID is returned for polling.
    """
    src = PANORAMA_DIR / filename
    if not src.exists():
        raise HTTPException(status_code=404, detail=f"Panorama not found: {filename}")
    if filename in _EXCLUDE:
        raise HTTPException(status_code=400, detail="Cannot activate a system file")

    shutil.copy2(str(src), str(PANORAMA_DIR / "room_panorama.jpg"))

    # Fast path: pre-cached masks available — copy them and return immediately
    cache = _cache_dir(filename)
    if (cache / "layout.json").exists():
        for f in cache.iterdir():
            shutil.copy2(str(f), str(PANORAMA_DIR / f.name))
        info = _build_info("room_panorama.jpg")
        # Return a fake "done" job so the frontend handles it the same way
        return {
            "job_id": "cached",
            "status": "done",
            "step": "Loaded from cache",
            "pct": 100,
            "error": "",
            "elapsed_s": 0,
            "panorama": info.model_dump(),
        }

    # Slow path: run detection in background
    return await detect_layout(DetectLayoutRequest(panorama="room_panorama.jpg"))
