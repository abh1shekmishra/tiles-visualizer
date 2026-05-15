# Tiles Visualizer — GPU Machine Handoff

## How to start a new Claude session with this context
Tell Claude exactly this:
> "Read HANDOFF.md fully, then explore the codebase. We're on a Linux machine with RTX 3080. Follow the setup steps in HANDOFF.md, then work through the improvements in priority order starting with SAM2 masks."

Claude will read this file, explore the code, and be ready to work. You do not need to re-explain the project.

---

## What this project is
An interior room tile visualizer (competitor to tilesview.ai). Users pick a room photo or 360° panorama, click a surface (floor/wall/ceiling), select a tile from the catalog, and see it rendered with physically-based shading in real time. All segmentation/masking is pre-computed offline — zero ML inference when the app is live.

## Current state (as of handoff)
- **Frontend**: React + TypeScript, Vite dev server on port 5173
- **Backend**: FastAPI + uvicorn on port 8000
- **10 pre-detected rooms**: 5 panoramas (360°) + 5 flat 2D room photos
- **28 tile textures** with PBR properties (roughness, shininess)
- **Models used**: HorizonNet (panorama layout) + Mask2Former swin-large (semantic masks) + GrabCut refinement (boundary cleanup)
- **Blocked on Mac**: SAM2 — requires torch≥2.5.1, only 2.2.2 available on Intel Mac Python 3.13. On Linux GPU this installs fine and unlocks much better masks.

---

## What the GPU machine unlocks (RTX 3080)

| Feature | Mac (current) | Linux + RTX 3080 |
|---|---|---|
| SAM2.1 hiera-large | ❌ Blocked | ✅ Pixel-perfect masks |
| Grounded-SAM2 | ❌ Blocked | ✅ Text-prompted segmentation |
| Pre-detection speed | ~7 min/room | ~15s/room |
| Live upload detection | Too slow | 2-3s/image, fully feasible |

---

## Setup on Windows (WSL2) or Linux

### 1. Install WSL2 + Ubuntu (Windows only)
```
wsl --install -d Ubuntu-22.04
```
Restart, then open Ubuntu terminal. CUDA works through WSL2 automatically with the NVIDIA Windows driver — no extra CUDA install needed inside WSL2.

### 2. Install Python 3.11 and pip
```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv python3.11-dev git
```

### 3. Clone the repo
```bash
git clone <your-github-repo-url> tiles-visualizer
cd tiles-visualizer
```

### 4. Create virtualenv and install dependencies
```bash
python3.11 -m venv .venv
source .venv/bin/activate

# PyTorch with CUDA 12.1 (matches RTX 3080)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Backend dependencies
pip install -r backend/requirements.txt

# SAM2 — NOW WORKS on Linux (was blocked on Mac)
pip install git+https://github.com/facebookresearch/sam2.git

# Verify CUDA is detected
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 5. Download HorizonNet checkpoint (312MB — not in git)
```bash
mkdir -p backend/ckpt
# Download from Google Drive:
# https://drive.google.com/open?id=16v1nhL9C2VZX-qQpikCsS6LiMJn3q6gO
# Save as: backend/ckpt/resnet50_rnn__st3d.pth
```
Or use gdown:
```bash
pip install gdown
gdown "https://drive.google.com/uc?id=16v1nhL9C2VZX-qQpikCsS6LiMJn3q6gO" -O backend/ckpt/resnet50_rnn__st3d.pth
```

### 6. HuggingFace models (auto-download on first run, ~4GB total)
These download automatically when first used. To pre-download explicitly:
```bash
python -c "
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
AutoImageProcessor.from_pretrained('facebook/mask2former-swin-large-ade-semantic')
Mask2FormerForUniversalSegmentation.from_pretrained('facebook/mask2former-swin-large-ade-semantic')
print('Mask2Former ready')
"
```

### 7. Run frontend setup
```bash
cd frontend
npm install
```

---

## Running the app

**Terminal 1 — backend:**
```bash
source .venv/bin/activate
cd backend
uvicorn app.main:app --port 8000 --reload
```

**Terminal 2 — frontend:**
```bash
cd frontend
npm run dev
```

Open: http://localhost:5173

---

## Pre-detection (masks already in git — skip if masks exist)
The 42 mask PNG files and `layout.json` files are committed to git for all 10 rooms. You should NOT need to re-run these. But if you add new images:

```bash
# Re-run for 2D rooms
source .venv/bin/activate
python predetect_rooms2d.py

# Re-run for panoramas (much faster on GPU — ~15s each vs 7min on Mac)
python predetect_samples.py

# Rebuild manifests
python build_manifests.py
```

---

## Key improvements to make on GPU machine (priority order)

### 1. Upgrade to SAM2 masks (highest impact)
`backend/app/services/grounded_sam_service.py` — `is_available()` returns False on Mac, True once SAM2 is installed. The pipeline automatically switches to Grounded-SAM2 (GroundingDINO boxes → SAM2 masks) with no code changes needed.

Just install SAM2, re-run `predetect_rooms2d.py` and `predetect_samples.py`, and rebuild manifests. Masks will be pixel-perfect instead of blob-like.

### 2. Live upload mode
With GPU, masks generate in 2-3s. Remove the pre-detection requirement and let users upload any photo:
- Add a file upload endpoint in `backend/app/routers/rooms.py`
- Call `segment_surfaces_with_fallback()` + `refine_mask()` inline
- Return mask URLs as presigned local paths

### 3. Better panorama alignment
Some panoramas may have slightly off wall segmentation due to HorizonNet being trained on Manhattan-world rooms. Can try LGT-Net (newer) as a replacement for HorizonNet.

### 4. Depth-aware tile scaling
`backend/app/services/depth_service.py` uses Depth Anything V2 Large. Currently not wired into the frontend rendering. Wire `depth_map` into `PanoramaViewer.tsx` so tile size auto-scales by distance.

---

## Architecture overview

```
tiles-visualizer/
├── frontend/src/
│   ├── App.tsx                  # State machine: landing → select → pano/room2d
│   ├── pages/LandingPage.tsx    # Animated landing with mode picker
│   ├── components/
│   │   ├── PanoramaViewer.tsx   # 360° equirect viewer, PBR tile rendering
│   │   ├── Room2DViewer.tsx     # Flat room photo viewer, PBR tile rendering
│   │   ├── ViewerLayout.tsx     # Shared sidebar layout (surfaces/tiles/settings tabs)
│   │   ├── TileCatalog.tsx      # Tile browser with category filter + search
│   │   └── SurfacePanel.tsx     # Surface list with applied tile thumbnails
│   ├── hooks/useApi.ts          # API calls: getPanoramas(), getRooms2d(), getMaterials()
│   └── types/index.ts           # MaterialInfo has roughness + shininess fields
│
├── backend/app/
│   ├── main.py                  # FastAPI app, static mounts for all room caches
│   ├── config.py                # Model IDs (Mask2Former, SAM2, GroundingDINO, Depth)
│   ├── routers/
│   │   ├── options.py           # GET /api/options/panoramas, /api/options/rooms2d
│   │   ├── rooms.py             # Room management
│   │   ├── segments.py          # On-demand segmentation (for new uploads)
│   │   └── materials.py        # Tile catalog from assets/textures/catalog.json
│   └── services/
│       ├── semantic_service.py      # Mask2Former primary, SegFormer fallback
│       ├── grounded_sam_service.py  # SAM2 + GroundingDINO (auto-used when available)
│       ├── segmentation_refine.py   # GrabCut boundary refinement
│       ├── layout_service.py        # HorizonNet panorama layout
│       ├── lighting.py              # Multi-scale Retinex lightmap extraction
│       └── depth_service.py         # Depth Anything V2 (wired to backend, not frontend yet)
│
├── assets/
│   ├── panorama/                # 5 panorama cache dirs, each has room_panorama.jpg + masks
│   ├── rooms/                   # 5 room JPEGs + pre-generated masks + manifest.json
│   └── textures/                # 28 CC0 tile textures + catalog.json (with roughness/shininess)
│
├── predetect_rooms2d.py         # Generate masks for 2D rooms (run offline)
├── predetect_samples.py         # Generate masks for panoramas (run offline)
└── build_manifests.py           # Rebuild panorama_manifest.json after detection
```

---

## PBR rendering (already implemented)
Both `PanoramaViewer.tsx` and `Room2DViewer.tsx` implement PBR-aware shading:
- `roughness < 0.25` → Glossy: deep shadows + bright specular + light direction detection
- `roughness 0.25-0.65` → Satin: medium shading + soft specular
- `roughness > 0.65` → Matte: flat Lambertian, no specular

The `roughness` value comes from `catalog.json` per tile and is passed through `MaterialInfo.roughness`.

---

## What's NOT in git (needs manual action)
1. `backend/ckpt/resnet50_rnn__st3d.pth` — 312MB, download from Google Drive (link above)
2. `.venv312/` or `.venv/` — recreate with pip commands above
3. HuggingFace model weights — auto-download on first `predetect_*` run (~4GB, one-time)
4. `frontend/node_modules/` — recreate with `npm install`
