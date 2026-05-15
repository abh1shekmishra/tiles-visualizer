from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import ROOMS_DIR, TEXTURES_DIR, PANORAMA_DIR
from app.routers import rooms, segments, materials, estimate, panorama, options
from app.services.sam_service import sam_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    sam_service.load_model()
    yield


app = FastAPI(title="Tiles Visualizer API", version="0.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5175", "http://127.0.0.1:5173", "http://127.0.0.1:5175"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Core static mounts
app.mount("/static/rooms",    StaticFiles(directory=str(ROOMS_DIR)),    name="rooms")
app.mount("/static/textures", StaticFiles(directory=str(TEXTURES_DIR)), name="textures")
app.mount("/static/panorama", StaticFiles(directory=str(PANORAMA_DIR)), name="panorama")

# Pre-detected panorama caches — each served under its own prefix
for _slug, _subdir in [
    ("pano_bathroom", "cache_pano_bathroom"),
    ("pano_bedroom",  "cache_pano_bedroom"),
    ("pano_living",   "cache_pano_living"),
    ("pano_lounge",   "cache_pano_lounge"),
    ("pano_sunlit",   "cache_pano_sunlit"),
]:
    _path = PANORAMA_DIR / _subdir
    if _path.exists():
        app.mount(f"/static/{_slug}", StaticFiles(directory=str(_path)), name=_slug)

app.include_router(rooms.router,     prefix="/api/rooms",     tags=["rooms"])
app.include_router(segments.router,  prefix="/api/segments",  tags=["segments"])
app.include_router(materials.router, prefix="/api/materials", tags=["materials"])
app.include_router(estimate.router,  prefix="/api/estimate",  tags=["estimate"])
app.include_router(panorama.router,  prefix="/api/panorama",  tags=["panorama"])
app.include_router(options.router,   prefix="/api/options",   tags=["options"])


@app.get("/api/health")
async def health():
    return {"status": "ok", "sam_loaded": sam_service.is_loaded()}
