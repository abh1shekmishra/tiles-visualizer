"""
Post-processing to sharpen Mask2Former segmentation boundaries.

Pipeline for 2D room images:
  1. GrabCut (cv2.GC_INIT_WITH_MASK) — colour-aware boundary snapping.
     Mask2Former gives us a strong prior (definite fg/bg via erosion/dilation).
     GrabCut refines that prior to image colour edges.

  2. Bilateral-filtered edge walk — bilateral filter preserves real colour edges
     while blurring across smooth regions, so morphological closing after it
     follows actual surface boundaries rather than pixel noise.

  3. Morphological cleanup — remove small islands, close small holes.

For panorama masks the geometry is ray-cast, so GrabCut isn't appropriate;
only the morphological cleanup is applied there.
"""

from __future__ import annotations

import cv2
import numpy as np


# ── GrabCut refinement ────────────────────────────────────────────────────────

def grabcut_refine(
    image_rgb: np.ndarray,
    coarse_mask: np.ndarray,     # uint8, 0 or 255
    dilate_px: int = 20,
    erode_px: int = 10,
    iters: int = 5,
) -> np.ndarray:
    """
    Refine a coarse binary mask using GrabCut with the mask as a prior.

    The coarse mask is converted to four GrabCut regions:
      • definitely foreground  — eroded inner core
      • definitely background  — pixels outside dilated mask
      • probably foreground    — dilated mask ∖ inner core
      • (no probably-bg region needed)

    Parameters
    ----------
    image_rgb   : H×W×3 uint8 RGB
    coarse_mask : H×W uint8 (0=bg, 255=fg)
    dilate_px   : how far to extend the uncertain band outward
    erode_px    : how far to shrink the definite-fg core inward
    iters       : GrabCut iterations

    Returns
    -------
    H×W uint8 (0 or 255)
    """
    if not coarse_mask.any():
        return coarse_mask.copy()

    h, w = image_rgb.shape[:2]

    # Work at reduced resolution for speed (max 800px on longest side)
    scale = min(1.0, 800 / max(h, w))
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        img_small   = cv2.resize(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), (new_w, new_h))
        mask_small  = cv2.resize(coarse_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
        dp, ep      = max(1, int(dilate_px * scale)), max(1, int(erode_px * scale))
    else:
        img_small, mask_small = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), coarse_mask.copy()
        dp, ep = dilate_px, erode_px

    # Build GrabCut mask
    kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*dp+1, 2*dp+1))
    ke = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*ep+1, 2*ep+1))

    dilated = cv2.dilate(mask_small, kd)
    eroded  = cv2.erode(mask_small,  ke)

    gc_mask = np.full(mask_small.shape, cv2.GC_BGD, dtype=np.uint8)
    gc_mask[dilated > 128]  = cv2.GC_PR_FGD   # uncertain band
    gc_mask[eroded  > 128]  = cv2.GC_FGD      # definite foreground

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(img_small, gc_mask, None, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return coarse_mask.copy()

    refined_small = np.where(
        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
    ).astype(np.uint8)

    # Upsample back if needed
    if scale < 1.0:
        refined = cv2.resize(refined_small, (w, h), interpolation=cv2.INTER_NEAREST)
    else:
        refined = refined_small

    return refined


# ── Bilateral-guided edge sharpening ─────────────────────────────────────────

def bilateral_sharpen(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """
    Use the bilateral-filtered image to guide mask boundary placement.

    The bilateral filter smooths across uniform regions while preserving
    sharp colour edges (surface boundaries). We use it to produce a soft
    floating-point mask from the hard binary, then threshold it at 0.5.
    """
    if not mask.any():
        return mask.copy()

    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    bf  = cv2.bilateralFilter(bgr, d, sigma_color, sigma_space)

    # Compute local colour difference at each pixel
    diff = cv2.absdiff(bgr.astype(np.float32), bf.astype(np.float32))
    edge_strength = diff.mean(axis=2)                          # H×W float32

    # Erode/dilate to get a narrow band around the mask boundary
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    inner = cv2.erode(mask, k5, iterations=3)
    outer = cv2.dilate(mask, k5, iterations=3)
    band  = (outer.astype(bool)) & (~inner.astype(bool))

    # Within the band, push boundary toward lower edge-strength side
    result = mask.copy()
    band_edge = edge_strength[band]
    if band_edge.size == 0:
        return result

    threshold = np.percentile(band_edge, 40)
    coords = np.argwhere(band)
    for y, x in coords:
        # Vote: are the neighbouring pixels within the mask?
        y1, y2 = max(0, y-2), min(mask.shape[0], y+3)
        x1, x2 = max(0, x-2), min(mask.shape[1], x+3)
        neighbour_fg  = int(mask[y1:y2, x1:x2].mean())
        if edge_strength[y, x] < threshold:
            # Keep the majority vote
            result[y, x] = 255 if neighbour_fg > 128 else 0

    return result


# ── Morphological cleanup ─────────────────────────────────────────────────────

def morphological_cleanup(
    mask: np.ndarray,
    close_px: int = 18,
    open_px: int = 6,
    min_area_frac: float = 0.003,
) -> np.ndarray:
    """
    1. MORPH_CLOSE — fills thin gaps and small holes.
    2. MORPH_OPEN  — removes tiny isolated blobs.
    3. Remove connected components smaller than min_area_frac of image.
    """
    h, w = mask.shape

    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*close_px+1, 2*close_px+1))
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*open_px+1,  2*open_px+1))

    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kc)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, ko)

    # Remove small components
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    min_px = int(h * w * min_area_frac)
    result = np.zeros_like(opened)
    for lbl in range(1, n_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_px:
            result[labels == lbl] = 255

    return result


# ── Full pipeline ─────────────────────────────────────────────────────────────

def refine_mask(
    image_rgb: np.ndarray,
    coarse_mask: np.ndarray,
    use_grabcut: bool = True,
    use_matting: bool = True,
) -> np.ndarray:
    """
    Full refinement pipeline:
      coarse_mask → GrabCut → morphological cleanup → ViTMatte alpha matting

    Returns an alpha mask (0..255 uint8). If ViTMatte is enabled and
    available, the boundary will be feathered with sub-pixel alpha values.
    Otherwise the output is hard-binary (0 or 255).
    """
    if not coarse_mask.any():
        return coarse_mask.copy()

    if use_grabcut:
        mask = grabcut_refine(image_rgb, coarse_mask)
    else:
        mask = coarse_mask.copy()

    mask = morphological_cleanup(mask)

    # Final pass: ViTMatte for fuzzy/sub-pixel boundaries (carpet edges,
    # baseboards, plants, fabric, etc.). Falls back silently if the model
    # isn't installed.
    if use_matting:
        try:
            from app.services.matting_service import compute_alpha_matte
            alpha = compute_alpha_matte(image_rgb, mask)
            if alpha is not None:
                mask = alpha
        except Exception as exc:
            print(f"[refine] matting skipped: {exc}")

    return mask
