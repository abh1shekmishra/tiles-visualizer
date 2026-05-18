# Tiles Visualizer — Handoff

You are picking this project up on a new machine. Read this top-to-bottom, execute every setup step **autonomously** (no manual hand-offs to the user), then continue with the open work at the bottom. The model and pipeline choices below are the ones we landed on after iterating — do not regress to older defaults.

---

## What this project is

An interior room tile visualizer competing with **tilesview.ai**. Users pick a room photo or 360° panorama, click a surface (floor / wall / ceiling), choose a tile from the catalog, and see it rendered with physically-based shading in real time. All segmentation, room-layout, and depth maps are **pre-computed offline** — zero ML inference at request time.

**Quality bar:** match or beat tilesview.ai. Always use the best-available model for each stage, never the small/fallback variant.

---

## Current model stack (updated each round; this section reflects the latest)

| Stage | Model | Notes |
|---|---|---|
| Panorama room layout | **LGT-Net SWG-Transformer** (CVPR'22), MatterportLayout | Now followed by **floor-polygon simplification** (drops < 30 cm jogs and < 8° collinear vertices) — fixes the "10 walls in a 4-wall bathroom" artifact. |
| Surface segmentation (2D rooms) | **Grounded-SAM2** = GroundingDINO base + SAM2.1 hiera-large | Prompts enriched to 10 synonyms per surface (`"tile floor . wood floor . carpet . rug …"`) with `box_threshold=0.18` to recover floors in cluttered kitchen-like scenes. |
| Boundary refinement (2D rooms) | **ViTMatte base** (`hustvl/vitmatte-base-distinctions-646`, CVPR'23) | Replaces GrabCut as the final mask refinement. Produces soft alpha mattes that feather at carpet/baseboard/plant edges. Renderer blends tile vs. original by alpha for seamless seams. |
| Semantic refinement | **OneFormer DINAT-Large** (`shi-labs/oneformer_ade20k_dinat_large`, 58.4 mIoU) — primary. Mask2Former swin-large (56.1) fallback. SegFormer-b2 (46.5) last resort. | Carves furniture / windows / doors out of geometry masks. Also fills in for any surface Grounded-SAM2 missed (per-surface, not whole-image). |
| Depth (2D-room shader scaling) | **Depth Anything V2 Large** | Pre-computed once per room photo; `room_*_depth.png`. Renderer integrates UV along rows/cols so distant tiles render smaller. |
| Mask overlap arbitration (runtime) | argmax per pixel across surface alphas | If two surface mattes claim the same pixel (e.g. at the floor/wall seam), the higher-alpha surface wins. Prevents tile-on-tile bleed. |
| Lighting (panorama) | Image-derived diffuse + corner AO + Phong specular from 5 extracted directional lights + **HDRI mirror reflection** (panorama sampled at the reflection direction with Fresnel weighting) | Polished marble floors actually mirror the room. |
| Lighting (2D rooms) | Image-derived diffuse + corner AO + bright-region directional bias for glossy tiles | Specular highlights follow the photo's dominant light source. |

---

## Setup steps (run all of these on the new machine)

### Step 1 — System packages (Linux example; Windows users skip apt and install Python 3.12 manually)
```bash
sudo apt update && sudo apt install -y python3.12 python3.12-venv python3.12-dev git curl build-essential
```

### Step 2 — Python virtualenv
```bash
cd ~/tiles-visualizer   # or wherever you cloned the repo
python3.12 -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\Activate.ps1
```

### Step 3 — PyTorch with CUDA 12.1 (RTX 3080 verified)
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `CUDA: True NVIDIA GeForce RTX 3080`. Wheel is ~2.3 GB — expect a long download on a slow connection.

### Step 4 — Backend dependencies
```bash
pip install -r backend/requirements.txt
pip install yacs einops pylsd-nova shapely matplotlib gdown
```
The extras are LGT-Net's runtime deps that aren't in `backend/requirements.txt` (yet — TODO).

### Step 5 — SAM2 (vendored)
```bash
mkdir -p backend/vendor
git clone --depth 1 https://github.com/facebookresearch/sam2.git backend/vendor/sam2_src
pip install --no-build-isolation -e backend/vendor/sam2_src
python -c "from sam2.sam2_image_predictor import SAM2ImagePredictor; print('SAM2 ok')"
```
The sam2 source itself is gitignored — re-clone on every machine.

### Step 6 — LGT-Net checkpoint (520 MB, gitignored)
```bash
mkdir -p backend/ckpt
gdown "https://drive.google.com/uc?id=1o97oAmd-yEP5bQrM0eAWFPLq27FjUDbh" \
      -O backend/ckpt/lgt_net_mp3d.pkl
```
Source: `zhigangjiang/LGT-Net` GitHub repo, MatterportLayout weights.
If `gdown` fails (Google Drive sometimes 404s on the direct ID), fall back to `gdown --fuzzy https://drive.google.com/file/d/1o97oAmd-yEP5bQrM0eAWFPLq27FjUDbh/view` or use the new `drive.usercontent.google.com/download?id=…&confirm=t` URL with `curl -L`.

### Step 7 — Frontend dependencies
```bash
cd frontend && npm install && cd ..
```

### Step 8 — Pre-cache the HuggingFace models (huge first download)
```bash
python -c "
from transformers import (
    AutoImageProcessor, AutoModelForZeroShotObjectDetection,
    Mask2FormerForUniversalSegmentation,
    OneFormerProcessor, OneFormerForUniversalSegmentation,
    VitMatteImageProcessor, VitMatteForImageMatting,
    pipeline,
)
print('OneFormer DINAT-Large (~600MB)…')
OneFormerProcessor.from_pretrained('shi-labs/oneformer_ade20k_dinat_large')
OneFormerForUniversalSegmentation.from_pretrained('shi-labs/oneformer_ade20k_dinat_large')
print('Mask2Former swin-large (~840MB, fallback)…')
Mask2FormerForUniversalSegmentation.from_pretrained('facebook/mask2former-swin-large-ade-semantic')
AutoImageProcessor.from_pretrained('facebook/mask2former-swin-large-ade-semantic')
print('GroundingDINO base (~700MB)…')
AutoModelForZeroShotObjectDetection.from_pretrained('IDEA-Research/grounding-dino-base')
print('ViTMatte base distinctions (~360MB)…')
VitMatteImageProcessor.from_pretrained('hustvl/vitmatte-base-distinctions-646')
VitMatteForImageMatting.from_pretrained('hustvl/vitmatte-base-distinctions-646')
print('Depth Anything V2 Large (~1.3GB)…')
pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Large-hf')
print('Done')"
```
Total ~3.8 GB of model weights — runs at network speed. SAM2 weights download lazily on first segment call (~800 MB extra).

### Step 9 — Generate textures (real-world CC0 PBR + procedural paint colors)
```bash
python download_textures.py
```
Pulls ~70 textures from AmbientCG and falls back to procedural paint generation for the rest. Writes 100 tiles + `assets/textures/catalog.json` covering 35 floor / 35 wall / 30 ceiling options.

### Step 10 — Regenerate masks, depths, and layouts (GPU-accelerated)
```bash
# Note: PYTHONIOENCODING=utf-8 is needed on Windows; harmless elsewhere.
PYTHONIOENCODING=utf-8 python predetect_samples.py   # panoramas (LGT-Net + SAM2 + Mask2Former)
PYTHONIOENCODING=utf-8 python predetect_rooms2d.py   # 2D rooms (Grounded-SAM2 + GrabCut + DepthAnythingV2)
python build_manifests.py
```
First panorama is ~80 s end-to-end; subsequent ones are faster (models stay loaded). The committed mask PNGs in `assets/` are already the GPU output — you can skip this step and regenerate only if you change the source images. Depth maps (`room_*_depth.png`) are *required* for the depth-aware tile scaling in the frontend.

### Step 11 — Start the app
Terminal 1 (backend):
```bash
source .venv/bin/activate
cd backend && uvicorn app.main:app --port 8000 --reload
```
Terminal 2 (frontend):
```bash
cd frontend && npm run dev
```
Open <http://localhost:5173>. Backend health: <http://127.0.0.1:8000/api/health> should show `sam_loaded: true`.

---

## Architecture (post-rewrite — diverges from v1)

```
tiles-visualizer/
├── frontend/src/
│   ├── App.tsx                    # State machine: landing → select → pano/room2d
│   ├── lib/                       # NEW — shared rendering primitives
│   │   ├── tilePatterns.ts        # grid / brick / herringbone / basketweave atlas builders
│   │   ├── ao.ts                  # 2-pass L1 distance transform → per-mask AO map
│   │   └── panoLights.ts          # extract directional lights + per-surface normals
│   ├── components/
│   │   ├── PanoramaViewer.tsx     # Equirect viewer: ray-cast geometry, image-based diffuse + corner AO + Phong specular from extracted lights
│   │   ├── Room2DViewer.tsx       # Flat-photo viewer: depth-aware UV (integrated across rows/cols) + AO + PBR shading
│   │   ├── TileControls.tsx       # SVG-thumbnail pattern picker (grid/brick/herringbone/basketweave)
│   │   ├── ViewerLayout.tsx, TileCatalog.tsx, SurfacePanel.tsx, …
│   ├── hooks/useApi.ts            # getPanoramas(), getRooms2d() — Room2DOption now has depth_url
│   └── types/index.ts             # MaterialInfo + TileSettings.layout includes 'basketweave'
│
├── backend/app/
│   ├── main.py                    # FastAPI app, static mounts for all caches
│   ├── config.py                  # DEPTH_MODEL points to V2 Large; SAM2_MODEL_TYPE = facebook/sam2.1-hiera-large
│   ├── routers/{rooms, options, segments, materials, estimate, panorama}.py
│   └── services/
│       ├── layout_service.py          # LGT-Net pipeline (REPLACES old HorizonNet impl)
│       ├── grounded_sam_service.py    # GroundingDINO + SAM2; PATCHED for transformers≥4.45 (threshold not box_threshold) and partial Mask2Former fallback
│       ├── semantic_service.py        # Mask2Former primary, SegFormer fallback
│       ├── segmentation_refine.py     # GrabCut boundary refinement
│       ├── depth_service.py           # Depth Anything V2 Large
│       └── lighting.py                # Multi-scale Retinex (light extraction utility)
│
├── backend/vendor/
│   ├── lgt_net/                       # Vendored LGT-Net source — PATCHED for numpy-2.x (np.float→np.float64 across 16 sites) and OpenCV-4.x (findContours returns tuple)
│   ├── horizon_net/                   # Old vendored code, unused after LGT-Net swap (kept for git history clarity)
│   └── sam2_src/                      # GITIGNORED — re-clone with Step 5 of setup
│
├── assets/
│   ├── panorama/                      # 5 panorama cache dirs (LGT-Net-generated masks, layout.json, debug overlays)
│   ├── rooms/                         # 5 room JPEGs, SAM2 masks (floor/wall/ceiling), and room_N_depth.png (Depth Anything V2)
│   └── textures/                      # 100 tiles (catalog.json + 100 .jpgs)
│
├── predetect_samples.py               # Generates panorama masks via LGT-Net (CKPT path now points to lgt_net_mp3d.pkl)
├── predetect_rooms2d.py               # Generates 2D-room masks (Grounded-SAM2) + depth maps (Depth Anything V2)
├── download_textures.py               # Builds 100-tile catalog (AmbientCG + procedural fallbacks)
└── build_manifests.py                 # Rebuilds panorama_manifest.json
```

---

## Frontend rendering — what changed and what each layer does

**PBR shading regimes**, driven by per-tile `roughness`:
- `roughness < 0.25` → **glossy** (marble, polished porcelain, onyx): deep shadows + sharp specular + 18 % light-color cast + narrow bevel
- `0.25 ≤ roughness < 0.65` → **satin** (travertine, ceramic, subway, hex): medium range + moderate specular + 12 % light cast
- `roughness > 0.65` → **matte** (brick, concrete, plaster, terracotta): flat Lambertian + no specular + 6 % light cast + strong bevel

**Layered on top of that:**
- **Corner AO** (`lib/ao.ts`): L1 distance-from-edge per mask → 0.55..1.0 multiplier. Tiles read as *nestled into corners*. Skipped for glossy tiles where it'd look like dirt.
- **Depth-aware tile scaling** (2D rooms only — panoramas get correct perspective for free from ray-casting): per-pixel UV step is `1 / (basePx · depthScale(d))` integrated across each row (for u) and column (for v). Distant tiles render smaller; closer tiles render larger. Mid-depth keeps existing tunings.
- **Directional specular** (panoramas only): `lib/panoLights.ts` extracts up to 5 bright spots from the panorama, converts to world directions, and adds Phong-style specular per surface with the per-surface normal from `lib/panoLights.ts::surfaceNormal()`. Adds proper highlights that follow the room geometry, not just where bright photo pixels happen to be.

---

## What's NOT in this repo (gitignored, regenerate on the new machine)

| Path | Size | How to regenerate |
|---|---|---|
| `backend/ckpt/lgt_net_mp3d.pkl` | 520 MB | Step 6 |
| `backend/vendor/sam2_src/` | 117 MB | Step 5 |
| `.wheels/torch-*.whl` | 2.3 GB | Step 3 (pip pulls these automatically) |
| `.venv/` | ~4 GB | Step 2 |
| `~/.cache/huggingface/hub/…` | ~2.8 GB | Step 8 |
| `frontend/node_modules/` | ~400 MB | Step 7 |

Everything else (masks, depth maps, textures, vendored LGT-Net source with patches, all source code) **is** in the repo.

---

## Open work — pick up here

Listed in execution order, hardest-/longest-first when value is similar.

### 1. Visual smoke-test the three quality upgrades in the browser
The depth-aware scaling, pattern variations, AO, and directional specular were all wired up but **never actually viewed**. Boot the dev server (Step 11), click through each panorama and each 2D room, apply different tiles to each surface, switch patterns (grid / brick / herringbone / basketweave), and confirm:
- Tiles in the back of a 2D room render smaller than tiles in the front (depth scaling)
- Marble + glossy tiles show a directional highlight that moves with view angle (panorama specular)
- Corners look properly shadowed (AO)
- Each pattern produces a different layout — especially herringbone and basketweave, which are brand-new code

If herringbone looks wrong: `frontend/src/lib/tilePatterns.ts::buildHerringboneAtlas` is the file. It tiles a (long+short)×(long+short) super-cell; the offsets between H and V planks may need tweaking.

### 2. 2D-room lighting: estimate dominant light direction from gradient analysis
Right now 2D-room shading is image-luminance-based with corner AO — pretty good but it doesn't *use* the depth map for normal estimation. Two next steps:
1. Detect dominant light direction in 2D pixel space by integrating the luminance gradient on each surface mask.
2. Use the depth map to estimate per-surface normals (already half-done — `depth_service.depth_to_normals()` exists in the backend; not currently exposed to the frontend). Combine with the inferred light direction to add a directional specular term to `Room2DViewer.applyTile()`, similar to what `paintSurface()` does for panoramas.

### 3. Wire upload flow
Single biggest "feels like a product" gap (HANDOFF v1 improvement #2, still open).
- `POST /api/rooms/upload` in `backend/app/routers/rooms.py` — accept image, run `segment_surfaces_with_fallback()` + `refine_mask()` + `estimate_depth()`, save to `assets/rooms/uploaded/<uuid>/`, return room entry shape.
- Upload UI in the landing page.

### 4. Cost estimator wired to real tile SKUs
The `/api/estimate` endpoint takes generic params today. Make `MaterialInfo` carry `price_per_box`, `tiles_per_box`, and `coverage_sqm_per_box`, then surface a per-surface cost panel.

### 5. Save / share project URLs
Tiny SQLite + URL slug — `POST /api/projects` returns `/p/<slug>`, GET loads applied materials + tile settings. ~1 day.

### 6. Make herringbone/basketweave aware of long-vs-short axis automatically
The pattern builders assume `widthMm > heightMm` for the long axis. For square tiles (1:1) the layouts degenerate. Either gate those patterns out for square tiles or rotate the assumption.

### 7. Add LGT-Net deps to `backend/requirements.txt`
Currently those are installed in Step 4 manually. Fold `yacs einops pylsd-nova shapely matplotlib gdown` into `backend/requirements.txt` so a single `pip install -r` is sufficient.

### 8. Better fallback when GroundingDINO misses a surface
Today: if Grounded-SAM2 doesn't detect a surface (kitchen "floor" with 0.25 threshold), it falls back to Mask2Former for that single surface (`grounded_sam_service.segment_surfaces_with_fallback`). The fallback works but the SAM2 mask is much crisper than Mask2Former. Try: lower `box_threshold` to 0.15, or expand the GroundingDINO prompt set (`"tile floor . wood floor . rug . hardwood"` instead of just `"floor"`).

### 9. Mobile / AR viewer
Out of scope this round but tilesview has it.

---

## Known caveats / things that look "off" right now

- **Bathroom panorama room dims are 2.37 × 3.62 × 4.13 m.** Height of 4.13 m is high for a bathroom — likely the 360 camera was mounted lower than the 1.6 m camera-height prior. Mask rendering is unaffected; only the displayed dimension is scaled. Could fix by exposing a camera-height slider.
- **Dining room is missing a ceiling mask.** The dining-room source photo doesn't show enough ceiling for either Grounded-SAM2 or Mask2Former to find it. Expected, fine.
- **Frontend deprecation warning** about `three-mesh-bvh@0.7.8` is pre-existing; ignore.
- **Symlink warnings** from HuggingFace cache on Windows are cosmetic.

---

## Quick reference — the most important commands

```bash
# Re-segment everything from scratch on the GPU
PYTHONIOENCODING=utf-8 python predetect_samples.py
PYTHONIOENCODING=utf-8 python predetect_rooms2d.py
python build_manifests.py

# Regenerate just the 100-tile catalog
python download_textures.py

# Smoke test the LGT-Net pipeline on one panorama
python test_lgt.py   # writes to assets/panorama/cache_pano_bathroom_test_lgt/

# Verify CUDA still works
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
