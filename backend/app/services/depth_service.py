"""
Monocular depth estimation via Depth Anything V2 (Small, ~150 MB).

Outputs:
  depth_map    – HW float32 in [0, 1] (1 = closest, 0 = furthest)
  normal_map   – HWC uint8 RGB surface normals encoded as (nx+1)/2 * 255
  ao_map       – HW uint8 ambient-occlusion approximation (255 = fully lit)

The depth model is lazy-loaded on first call and cached as a singleton.
On Intel/CPU-only machines inference takes ~2–4 s for a 640-px image.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# Depth Anything V2 Large — best monocular depth, ~1.3 GB
# Falls back to Small variant if Large is unavailable.
_pipe = None
_HAS_TRANSFORMERS = False


def _lazy_load():
    global _pipe, _HAS_TRANSFORMERS
    if _pipe is not None:
        return _pipe
    try:
        from transformers import pipeline  # type: ignore
        from app.config import DEPTH_MODEL

        logger.info("Loading depth model %s …", DEPTH_MODEL)
        _pipe = pipeline(
            task="depth-estimation",
            model=DEPTH_MODEL,
        )
        _HAS_TRANSFORMERS = True
        logger.info("Depth model loaded.")
    except Exception as exc:
        logger.warning("Depth model unavailable (%s) — depth features disabled.", exc)
        _pipe = None
    return _pipe


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def estimate_depth(image_rgb: np.ndarray) -> np.ndarray | None:
    """
    Run depth estimation.  Returns HW float32 depth in [0, 1] (1 = nearest).
    Returns None if the model is unavailable.

    The image is automatically resized to ≤640 px on the longest side before
    inference so CPU time is manageable, then upsampled back.
    """
    pipe = _lazy_load()
    if pipe is None:
        return None

    h, w = image_rgb.shape[:2]
    max_dim = 640
    scale = min(1.0, max_dim / max(h, w))
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    pil_img = Image.fromarray(image_rgb).resize((new_w, new_h), Image.BICUBIC)

    try:
        result = pipe(pil_img)
    except Exception as exc:
        logger.warning("Depth inference failed: %s", exc)
        return None

    raw = np.array(result["depth"], dtype=np.float32)

    # Normalize to [0, 1] and invert so 1 = closest
    d_min, d_max = raw.min(), raw.max()
    if d_max - d_min < 1e-6:
        depth = np.full((new_h, new_w), 0.5, dtype=np.float32)
    else:
        depth = (raw - d_min) / (d_max - d_min)
        # Most depth models return disparity (large = close); keep that convention
        # so 1 = closest.

    # Upsample to original resolution
    if (new_h, new_w) != (h, w):
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)

    return depth


def depth_to_normals(depth: np.ndarray) -> np.ndarray:
    """
    Estimate per-pixel surface normals from a depth map via Sobel gradients.

    Returns HWC uint8 RGB where (128, 128, 255) is a flat surface pointing
    toward the camera — standard OpenGL normal-map encoding.
    """
    # Sobel gradients
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=5)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=5)

    # Build normal vectors: N = normalize(-gx, -gy, 1)
    nz = np.ones_like(gx)
    length = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-8
    nx = -gx / length
    ny = -gy / length
    nz_n = nz / length

    # Encode to uint8: (n * 0.5 + 0.5) * 255
    normal_map = np.stack([
        np.clip(nx * 0.5 + 0.5, 0, 1),
        np.clip(ny * 0.5 + 0.5, 0, 1),
        np.clip(nz_n * 0.5 + 0.5, 0, 1),
    ], axis=-1)

    return (normal_map * 255).astype(np.uint8)


def depth_to_ao(depth: np.ndarray, radius: int = 8, samples: int = 12) -> np.ndarray:
    """
    Approximate ambient occlusion from depth.

    For each pixel we check `samples` neighbours in a circular pattern.
    If the neighbours are significantly closer (higher depth value) they occlude
    the sky hemisphere and darken the pixel.

    Returns HW uint8 (255 = fully lit, lower = more occluded).
    This approximates the contact shadows at room corners, under furniture, etc.
    """
    h, w = depth.shape
    ao = np.ones((h, w), dtype=np.float32)

    # Sample directions evenly distributed on the circle
    angles = np.linspace(0, 2 * np.pi, samples, endpoint=False)

    for angle in angles:
        dx = int(round(np.cos(angle) * radius))
        dy = int(round(np.sin(angle) * radius))

        # Shift depth map by (dx, dy)
        shifted = np.roll(depth, dy, axis=0)
        shifted = np.roll(shifted, dx, axis=1)

        # Where the neighbour is closer (higher) = occlusion
        diff = shifted - depth
        occlusion = np.clip(diff, 0, 0.3) / 0.3  # normalize contribution
        ao -= occlusion / samples

    ao = np.clip(ao, 0, 1)

    # Mild blur to soften the AO
    ksize = radius * 2 + 1
    ao = cv2.GaussianBlur(ao, (ksize, ksize), radius * 0.5)

    return (ao * 255).clip(0, 255).astype(np.uint8)


def compute_depth_maps(image_rgb: np.ndarray) -> dict:
    """
    Full depth analysis pipeline.  Returns a dict with:
      'depth'      – HW float32 [0,1] or None
      'normals'    – HWC uint8 RGB normal map or None
      'ao'         – HW uint8 AO map or None
      'available'  – bool
    """
    depth = estimate_depth(image_rgb)
    if depth is None:
        return {"depth": None, "normals": None, "ao": None, "available": False}

    normals = depth_to_normals(depth)
    ao = depth_to_ao(depth)

    return {"depth": depth, "normals": normals, "ao": ao, "available": True}
