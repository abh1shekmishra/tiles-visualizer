from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR.parent / "assets"
ROOMS_DIR = ASSETS_DIR / "rooms"
TEXTURES_DIR = ASSETS_DIR / "textures"
PANORAMA_DIR = ASSETS_DIR / "panorama"

ROOMS_DIR.mkdir(parents=True, exist_ok=True)
TEXTURES_DIR.mkdir(parents=True, exist_ok=True)
PANORAMA_DIR.mkdir(parents=True, exist_ok=True)

# ── Segmentation ─────────────────────────────────────────────────────────────

# SAM 2.1 — largest / most accurate variant
# Install: pip install git+https://github.com/facebookresearch/sam2.git
SAM_MODEL_TYPE = "facebook/sam2.1-hiera-large"

# OneFormer DINAT-Large — current best semantic segmentation on ADE20K
# (58.4 mIoU). Used as primary; Mask2Former is the next-best fallback.
ONEFORMER_MODEL = "shi-labs/oneformer_ade20k_dinat_large"

# Mask2Former swin-large — 56.1 mIoU on ADE20K. Fallback if OneFormer
# can't be loaded.
MASK2FORMER_MODEL = "facebook/mask2former-swin-large-ade-semantic"

# GroundingDINO — zero-shot object detection via text prompts
# Used together with SAM2 for text-prompted mask generation ("floor", "wall", …)
GROUNDING_DINO_MODEL = "IDEA-Research/grounding-dino-base"

# ── Depth ─────────────────────────────────────────────────────────────────────

# Depth Anything V2 Large — best monocular depth estimation
# (was Small; Large gives substantially better surface normals and AO)
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Large-hf"

# ── Upload limits ─────────────────────────────────────────────────────────────
MAX_IMAGE_DIMENSION = 2048
ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
