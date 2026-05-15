# Tiles Visualizer — GPU Machine Handoff

## Instructions for Claude
You are picking up this project on a new machine (Linux, RTX 3080, CUDA). Read this document fully, then execute every setup step below autonomously. Do not ask the user to do anything manually — you run all the commands yourself. Once setup is complete, continue with the improvements listed at the bottom.

---

## What this project is
An interior room tile visualizer (competitor to tilesview.ai). Users pick a room photo or 360° panorama, click a surface (floor/wall/ceiling), select a tile from the catalog, and see it rendered with physically-based shading in real time. All segmentation/masking is pre-computed offline — zero ML inference when the app is live.

---

## Step 1 — System packages
```bash
sudo apt update && sudo apt install -y python3.11 python3.11-venv python3.11-dev git curl build-essential
```

## Step 2 — Python virtualenv
```bash
cd ~/tiles-visualizer   # or wherever the repo was cloned
python3.11 -m venv .venv
source .venv/bin/activate
```

## Step 3 — PyTorch with CUDA (RTX 3080 = CUDA 12.1)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected output: `CUDA: True NVIDIA GeForce RTX 3080`

## Step 4 — Backend dependencies
```bash
pip install -r backend/requirements.txt
```

## Step 5 — SAM2 (was blocked on Mac, works on Linux with CUDA PyTorch)
```bash
pip install git+https://github.com/facebookresearch/sam2.git
python -c "import sam2; print('SAM2 installed ok')"
```

## Step 6 — Download HorizonNet checkpoint (312MB, not in git)
```bash
mkdir -p backend/ckpt
pip install gdown
gdown "https://drive.google.com/uc?id=16v1nhL9C2VZX-qQpikCsS6LiMJn3q6gO" -O backend/ckpt/resnet50_rnn__st3d.pth
ls -lh backend/ckpt/resnet50_rnn__st3d.pth   # should show ~312MB
```

## Step 7 — Frontend dependencies
```bash
cd frontend && npm install && cd ..
```

## Step 8 — Pre-download HuggingFace models (prevents cold-start delay later)
```bash
python -c "
from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
print('Downloading Mask2Former swin-large...')
AutoImageProcessor.from_pretrained('facebook/mask2former-swin-large-ade-semantic')
Mask2FormerForUniversalSegmentation.from_pretrained('facebook/mask2former-swin-large-ade-semantic')
print('Done')
"
```

## Step 9 — Re-run pre-detection with SAM2 (much faster on GPU, better masks)
The masks from Mac are already in the repo, but SAM2 produces significantly better results. Re-run to replace them:
```bash
source .venv/bin/activate
python predetect_rooms2d.py     # 2D room masks — now uses Grounded-SAM2 instead of Mask2Former
python predetect_samples.py     # panorama masks — ~15s each instead of 7min on Mac
python build_manifests.py       # rebuild manifests after new masks
```

## Step 10 — Start the app
Terminal 1 (backend):
```bash
source .venv/bin/activate
cd backend
uvicorn app.main:app --port 8000 --reload
```

Terminal 2 (frontend):
```bash
cd frontend
npm run dev
```

Open: http://localhost:5173

---

## Architecture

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
│       ├── grounded_sam_service.py  # SAM2 + GroundingDINO — auto-used when SAM2 installed
│       ├── segmentation_refine.py   # GrabCut boundary refinement on top of SAM2/Mask2Former
│       ├── layout_service.py        # HorizonNet panorama layout detection
│       ├── lighting.py              # Multi-scale Retinex lightmap extraction
│       └── depth_service.py         # Depth Anything V2 (backend ready, not wired to frontend yet)
│
├── assets/
│   ├── panorama/                # 5 panorama cache dirs, each with room_panorama.jpg + masks + layout.json
│   ├── rooms/                   # 5 room JPEGs + pre-generated masks + manifest.json
│   └── textures/                # 28 CC0 tile textures + catalog.json (roughness/shininess per tile)
│
├── predetect_rooms2d.py         # Generate masks for 2D rooms (run offline)
├── predetect_samples.py         # Generate masks for panoramas (run offline)
└── build_manifests.py           # Rebuild panorama_manifest.json after detection
```

---

## PBR rendering (already implemented)
Both `PanoramaViewer.tsx` and `Room2DViewer.tsx` implement material-aware shading driven by `roughness` (0=mirror, 1=matte):
- `roughness < 0.25` → Glossy: deep shadows + bright specular + directional light detection
- `roughness 0.25–0.65` → Satin: medium shading + soft specular
- `roughness > 0.65` → Matte: flat Lambertian, no specular

The `roughness` value comes from `assets/textures/catalog.json` per tile and flows through `MaterialInfo.roughness` in the frontend.

---

## Models used (and why)
| Model | Purpose | Notes |
|---|---|---|
| HorizonNet ResNet50+RNN | Panorama room layout (floor/wall/ceiling geometry) | Checkpoint in `backend/ckpt/` — download in Step 6 |
| Mask2Former swin-large | Semantic segmentation fallback | Auto-downloads from HuggingFace |
| GroundingDINO base | Text-prompted bounding boxes for SAM2 | Auto-downloads |
| SAM2.1 hiera-large | Pixel-perfect instance masks | Install in Step 5 |
| Depth Anything V2 Large | Monocular depth (backend ready) | Auto-downloads |

The pipeline in `grounded_sam_service.py` automatically uses SAM2 when available, falls back to Mask2Former if not. On this machine SAM2 is available so it will use the best path.

---

## Improvements to make (in priority order)

### 1. Verify SAM2 masks are better (after Step 9)
After re-running pre-detection, visually compare old masks vs new in the app. SAM2 gives pixel-level boundary accuracy instead of the blob-like Mask2Former output. Floor/wall boundaries should no longer bleed over furniture edges.

### 2. Live upload mode
With GPU, masks generate in 2–3s. Wire up file upload so users can drop in any room photo:
- Add `POST /api/rooms/upload` endpoint in `backend/app/routers/rooms.py`
- Save uploaded image, call `segment_surfaces_with_fallback()` + `refine_mask()`
- Return the room entry (id, surfaces, mask_urls) same shape as manifest
- Add upload UI button on the room selector page (`frontend/src/pages/RoomSelector.tsx`)

### 3. Depth-aware tile scaling
`depth_service.py` already runs Depth Anything V2. Wire the depth map into `PanoramaViewer.tsx`:
- Fetch depth map via new `/api/panorama/{id}/depth` endpoint
- In `paintSurface()`, scale tile size by depth value at each pixel so tiles appear smaller in the distance

### 4. More tile textures
Add more tiles to `assets/textures/` and update `assets/textures/catalog.json`. Each entry needs: `id`, `name`, `category` (floor/wall/ceiling), `width_mm`, `height_mm`, `roughness` (0–1), `shininess` (glossy/satin/matte), `thumbnail_url`, `texture_url`.

### 5. Better panorama layout (optional)
HorizonNet works well but was trained on Manhattan-world rooms. For complex rooms, consider LGT-Net as a drop-in replacement in `layout_service.py`.
