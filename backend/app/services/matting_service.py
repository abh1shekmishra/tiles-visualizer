"""
Alpha matting via ViTMatte (hustvl/vitmatte-base-distinctions-646, CVPR'23).

Replaces (or layers on top of) GrabCut for refining the boundary of a
coarse surface mask. ViTMatte takes the image + a trimap (definite-fg /
definite-bg / unknown) and outputs a per-pixel alpha value in [0,1]. We
use that as the FINAL mask — sharp 1.0 in the surface interior, sharp 0.0
outside, and feathered values across the boundary band.

This dramatically improves the look at fuzzy boundaries (carpet edges,
baseboards, rugs, fern fronds, etc.) where a hard binary mask leaks the
tile texture onto the wrong surface.

The model is lazy-loaded as a singleton and cached.
"""

from __future__ import annotations

import logging
import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Best public ViTMatte checkpoint — trained on Distinctions-646 (real-world
# photos, not synthetic). Small variant is ~110 MB, base is ~360 MB.
VITMATTE_MODEL = "hustvl/vitmatte-base-distinctions-646"

_processor = None
_model = None
_torch = None
_device = None


def is_available() -> bool:
    try:
        from transformers import VitMatteForImageMatting  # noqa: F401
        return True
    except ImportError:
        return False


def _lazy_load():
    global _processor, _model, _torch, _device
    if _model is not None:
        return _model
    try:
        import torch
        from transformers import VitMatteImageProcessor, VitMatteForImageMatting

        _torch = torch
        _device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info("Loading ViTMatte (%s) on %s …", VITMATTE_MODEL, _device)
        _processor = VitMatteImageProcessor.from_pretrained(VITMATTE_MODEL)
        _model = VitMatteForImageMatting.from_pretrained(VITMATTE_MODEL).to(_device).eval()
        logger.info("ViTMatte loaded.")
    except Exception as exc:
        logger.warning("ViTMatte unavailable (%s) — alpha matting disabled.", exc)
        _model = None
    return _model


def _build_trimap(
    binary_mask: np.ndarray,
    fg_erode_px: int = 12,
    bg_dilate_px: int = 18,
) -> np.ndarray:
    """Make a 3-class trimap from a binary mask.

    255 = definitely foreground (eroded inner core)
    0   = definitely background (outside dilated mask)
    128 = unknown (annular band where ViTMatte does the work)

    Larger band → ViTMatte has more freedom to redraw the edge; smaller
    band → trusts the input mask more. Defaults work well for room photos.
    """
    if not binary_mask.any():
        return np.zeros_like(binary_mask)

    k_erode  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * fg_erode_px + 1,)  * 2)
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * bg_dilate_px + 1,) * 2)

    fg = cv2.erode(binary_mask,  k_erode)   > 128
    bg_outer = cv2.dilate(binary_mask, k_dilate) > 128

    trimap = np.full_like(binary_mask, 0, dtype=np.uint8)
    trimap[bg_outer] = 128       # unknown band starts where dilation reaches
    trimap[fg]       = 255       # definitely foreground (eroded core)
    return trimap


def compute_alpha_matte(
    image_rgb: np.ndarray,
    binary_mask: np.ndarray,
    max_dim: int = 1280,
) -> np.ndarray | None:
    """Refine `binary_mask` (uint8, 0/255) into an alpha matte (uint8 0..255)
    using ViTMatte. Returns None if the model is unavailable.

    The matte preserves the interior of the mask perfectly (alpha=255) and
    feathers the boundary across the unknown trimap band.
    """
    model = _lazy_load()
    if model is None:
        return None

    if not binary_mask.any():
        return np.zeros_like(binary_mask)

    h, w = image_rgb.shape[:2]

    # ViTMatte is heavy — run at reduced resolution if the input is huge,
    # then resize the alpha matte back to original.
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img_small  = cv2.resize(image_rgb,  (new_w, new_h), interpolation=cv2.INTER_AREA)
        mask_small = cv2.resize(binary_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    else:
        img_small, mask_small = image_rgb, binary_mask

    trimap_small = _build_trimap(mask_small)

    # ViTMatte expects multiples of 16 for both dimensions — pad if needed.
    pad_h = (16 - img_small.shape[0] % 16) % 16
    pad_w = (16 - img_small.shape[1] % 16) % 16
    if pad_h or pad_w:
        img_small    = cv2.copyMakeBorder(img_small,    0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        trimap_small = cv2.copyMakeBorder(trimap_small, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    pil_img    = Image.fromarray(img_small)
    pil_trimap = Image.fromarray(trimap_small)

    inputs = _processor(images=pil_img, trimaps=pil_trimap, return_tensors="pt")
    inputs = {k: v.to(_device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with _torch.no_grad():
        outputs = model(**inputs)

    # `alphas` shape: (B, 1, H, W) — float in [0, 1]
    alpha = outputs.alphas[0, 0].cpu().numpy()
    alpha = np.clip(alpha, 0.0, 1.0)

    # Crop off the padding
    if pad_h or pad_w:
        alpha = alpha[:alpha.shape[0] - pad_h, :alpha.shape[1] - pad_w]

    # Upsample to the original resolution if we ran at reduced size
    if scale < 1.0:
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)

    return (alpha * 255.0).clip(0, 255).astype(np.uint8)
