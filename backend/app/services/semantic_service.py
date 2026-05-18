"""
Semantic segmentation — best available model per availability.

Priority (all on ADE20K 150-class label space, downstream IDs unchanged):
  1. OneFormer DINAT-Large (ADE20K semantic, 58.4 mIoU)  — BEST
  2. Mask2Former swin-large (56.1 mIoU)                  — FALLBACK
  3. SegFormer-b2 (46.5 mIoU)                            — LAST RESORT
"""
from __future__ import annotations

import os
import numpy as np
from PIL import Image

# ── ADE20K class id sets (shared by both models) ──────────────────────────────

ADE_WALL_IDS = {0}
ADE_FLOOR_IDS = {3, 6, 9, 11, 13, 28, 52}
ADE_CEILING_IDS = {5}

ADE_FURNITURE_IDS = {
    7, 10, 15, 19, 23, 24, 30, 31, 33, 34, 35, 36, 39, 41,
    44, 45, 47, 50, 56, 57, 62, 63, 64, 65, 66, 67, 69, 70,
    71, 74, 75, 78, 82, 83, 89, 97, 99, 108, 110, 112, 115,
    117, 119, 120, 124, 125, 129, 130, 131, 133, 134, 135,
    138, 139, 142, 143, 147, 148,
}

# ── Lazy-loaded model state ───────────────────────────────────────────────────

_backend: str | None = None   # "oneformer" | "mask2former" | "segformer"
_processor = None
_model = None
_torch = None
_device = None


def _lazy_load():
    global _backend, _processor, _model, _torch, _device
    if _model is not None:
        return

    import torch
    _torch = torch
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    import logging
    log = logging.getLogger(__name__)

    # ── 1) OneFormer DINAT-Large — best quality on ADE20K ────────────────────
    try:
        from transformers import (  # type: ignore
            OneFormerProcessor,
            OneFormerForUniversalSegmentation,
        )
        from app.config import ONEFORMER_MODEL

        log.info("Loading OneFormer (%s) on %s …", ONEFORMER_MODEL, _device)
        _processor = OneFormerProcessor.from_pretrained(ONEFORMER_MODEL)
        _model = OneFormerForUniversalSegmentation.from_pretrained(
            ONEFORMER_MODEL
        ).to(_device).eval()
        _backend = "oneformer"
        log.info("OneFormer loaded.")
        return
    except Exception as exc:
        log.warning("OneFormer unavailable (%s) — trying Mask2Former.", exc)

    # ── 2) Mask2Former swin-large ─────────────────────────────────────────────
    try:
        from transformers import (  # type: ignore
            AutoImageProcessor,
            Mask2FormerForUniversalSegmentation,
        )
        from app.config import MASK2FORMER_MODEL

        _processor = AutoImageProcessor.from_pretrained(MASK2FORMER_MODEL)
        _model = Mask2FormerForUniversalSegmentation.from_pretrained(
            MASK2FORMER_MODEL
        ).to(_device).eval()
        _backend = "mask2former"
        return
    except Exception as exc:
        log.warning("Mask2Former unavailable (%s) — falling back to SegFormer-b2.", exc)

    # ── 3) Fallback: SegFormer-b2 ─────────────────────────────────────────────
    from transformers import (  # type: ignore
        SegformerImageProcessor,
        SegformerForSemanticSegmentation,
    )
    _model_name = os.environ.get(
        "ADE20K_MODEL", "nvidia/segformer-b2-finetuned-ade-512-512"
    )
    _processor = SegformerImageProcessor.from_pretrained(_model_name)
    _model = SegformerForSemanticSegmentation.from_pretrained(_model_name).to(_device).eval()
    _backend = "segformer"


# ── Inference ─────────────────────────────────────────────────────────────────

def _make_inputs(pil_image: Image.Image):
    """Construct processor inputs, accounting for OneFormer's task token."""
    if _backend == "oneformer":
        return _processor(
            images=pil_image, task_inputs=["semantic"], return_tensors="pt"
        )
    return _processor(images=pil_image, return_tensors="pt")


def _infer(pil_image: Image.Image, target_hw: tuple[int, int]) -> np.ndarray:
    """Return HW uint16 array of ADE20K class ids at original resolution."""
    _lazy_load()
    H, W = target_hw

    inputs = _make_inputs(pil_image)
    inputs = {k: v.to(_device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with _torch.no_grad():
        outputs = _model(**inputs)

    if _backend in ("oneformer", "mask2former"):
        # Both expose post_process_semantic_segmentation with the same signature.
        seg = _processor.post_process_semantic_segmentation(
            outputs, target_sizes=[(H, W)]
        )[0]
        return seg.cpu().numpy().astype(np.uint16)

    # SegFormer path
    logits = _torch.nn.functional.interpolate(
        outputs.logits, size=(H, W), mode="bilinear", align_corners=False
    )
    return logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint16)


def segment_pano(
    pano_rgb: np.ndarray,
    infer_size=(1024, 512),
    tiled: bool = True,
    n_tiles: int = 4,
    tile_res: int = 512,
    tile_overlap: float = 0.25,
) -> np.ndarray:
    """Segment an equirectangular panorama. Returns HW uint16 class-id map."""
    if tiled:
        return _segment_pano_tiled(pano_rgb, n_tiles=n_tiles, tile_res=tile_res, overlap=tile_overlap)
    H, W = pano_rgb.shape[:2]
    small = Image.fromarray(pano_rgb).resize(infer_size, Image.BICUBIC)
    return _infer(small, (H, W))


def _segment_pano_tiled(
    pano_rgb: np.ndarray,
    n_tiles: int = 4,
    tile_res: int = 512,
    overlap: float = 0.25,
) -> np.ndarray:
    _lazy_load()
    H, W = pano_rgb.shape[:2]
    num_classes = _model.config.num_labels

    base_w = W // n_tiles
    tile_w = int(round(base_w * (1.0 + overlap)))
    x = np.arange(tile_w, dtype=np.float32)
    window_1d = np.clip(0.5 - 0.5 * np.cos(2.0 * np.pi * (x + 0.5) / tile_w), 1e-3, None)

    logit_accum = np.zeros((num_classes, H, W), dtype=np.float32)
    weight_accum = np.zeros((H, W), dtype=np.float32)

    for i in range(n_tiles):
        start = (i * base_w - (tile_w - base_w) // 2) % W
        cols = (np.arange(tile_w) + start) % W
        crop = pano_rgb[:, cols, :]
        pil = Image.fromarray(crop).resize((tile_res, tile_res), Image.BICUBIC)

        inputs = _make_inputs(pil)
        inputs = {k: v.to(_device) if hasattr(v, "to") else v for k, v in inputs.items()}
        with _torch.no_grad():
            outputs = _model(**inputs)

        if _backend in ("oneformer", "mask2former"):
            # Universal-segmentation models — use the high-level
            # post-processor that handles its query-based outputs, then
            # treat the result as a one-hot vote in the logit accumulator.
            seg = _processor.post_process_semantic_segmentation(
                outputs, target_sizes=[(H, tile_w)]
            )[0].cpu().numpy().astype(np.int32)
            one_hot = np.zeros((num_classes, H, tile_w), dtype=np.float32)
            for cls in range(num_classes):
                one_hot[cls][seg == cls] = 1.0
            logit_accum[:, :, cols] += one_hot * window_1d[None, None, :]
        else:
            logits = outputs.logits  # 1×C×h×w (SegFormer)
            up = _torch.nn.functional.interpolate(
                logits, size=(H, tile_w), mode="bilinear", align_corners=False
            )[0].cpu().numpy()
            logit_accum[:, :, cols] += (up * window_1d[None, None, :]).astype(np.float32)

        weight_accum[:, cols] += window_1d[None, :]

    weight_accum = np.maximum(weight_accum, 1e-6)
    logit_accum /= weight_accum[None, :, :]
    return np.argmax(logit_accum, axis=0).astype(np.uint16)


# ── Utility functions (unchanged interface) ───────────────────────────────────

def occluder_mask_from_ids(semantic_ids: np.ndarray, dilate_px: int = 6) -> np.ndarray:
    import cv2
    wfc = (
        np.isin(semantic_ids, list(ADE_WALL_IDS))
        | np.isin(semantic_ids, list(ADE_FLOOR_IDS))
        | np.isin(semantic_ids, list(ADE_CEILING_IDS))
    )
    occ = (~wfc).astype(np.uint8)
    if dilate_px > 0:
        k = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        occ = cv2.dilate(occ, kernel, iterations=1)
    return occ.astype(bool)


def surface_class_mask(semantic_ids: np.ndarray, surface_kind: str) -> np.ndarray:
    keep = {"wall": ADE_WALL_IDS, "floor": ADE_FLOOR_IDS, "ceiling": ADE_CEILING_IDS}[surface_kind]
    mask = np.zeros(semantic_ids.shape, dtype=bool)
    for cid in keep:
        mask |= semantic_ids == cid
    return mask


def id2label() -> dict:
    _lazy_load()
    return dict(_model.config.id2label)


def save_debug_overlay(pano_rgb: np.ndarray, semantic_ids: np.ndarray, out_path: str, alpha: float = 0.55) -> None:
    rng = np.random.default_rng(0)
    palette = rng.integers(0, 255, size=(256, 3), dtype=np.uint8)
    palette[0] = (180, 140, 110)
    palette[3] = (230, 160, 60)
    palette[5] = (90, 130, 220)
    palette[8] = (80, 220, 220)
    palette[14] = (200, 50, 200)
    ids = semantic_ids.copy()
    ids[ids >= 256] = 0
    overlay = palette[ids.astype(np.uint8)]
    blend = (pano_rgb.astype(np.float32) * (1 - alpha) + overlay.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    Image.fromarray(blend).save(out_path, quality=85)
