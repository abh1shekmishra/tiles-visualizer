"""
Grounded-SAM2 — text-prompted instance segmentation.

Pipeline:
  1. GroundingDINO  (IDEA-Research/grounding-dino-base)
     Detects bounding boxes for arbitrary text prompts.
     "floor . wall . ceiling ." → boxes per label.

  2. SAM 2.1 hiera-large
     Produces pixel-perfect masks from the GroundingDINO boxes.

This is the state-of-the-art zero-shot approach: far more accurate than
class-grid models (SegFormer / Mask2Former) at surface boundaries and
especially good at disambiguating floor vs. rug, wall vs. curtain, etc.

Requirements:
  pip install git+https://github.com/facebookresearch/sam2.git
  transformers>=4.40.0   (GroundingDINO is bundled in transformers)

Both models are lazy-loaded and cached as singletons.
"""
from __future__ import annotations

import logging
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_dino_processor = None
_dino_model = None
_sam_predictor = None
_torch = None

_AVAILABLE = None   # None = not yet checked


def is_available() -> bool:
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    try:
        import torch  # noqa: F401
        from transformers import AutoModelForZeroShotObjectDetection  # noqa: F401
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: F401
        _AVAILABLE = True
    except ImportError:
        _AVAILABLE = False
    return _AVAILABLE


def _lazy_load():
    global _dino_processor, _dino_model, _sam_predictor, _torch

    if _dino_model is not None:
        return

    import torch
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection  # type: ignore
    from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
    from app.config import GROUNDING_DINO_MODEL, SAM_MODEL_TYPE

    _torch = torch
    device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Loading GroundingDINO (%s) on %s …", GROUNDING_DINO_MODEL, device)
    _dino_processor = AutoProcessor.from_pretrained(GROUNDING_DINO_MODEL)
    _dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
        GROUNDING_DINO_MODEL
    ).to(device).eval()

    logger.info("Loading SAM2 (%s) on %s …", SAM_MODEL_TYPE, device)
    _sam_predictor = SAM2ImagePredictor.from_pretrained(SAM_MODEL_TYPE, device=device)

    logger.info("Grounded-SAM2 ready.")


# Richer prompt families — GroundingDINO needs concrete visual nouns. The
# bare class names (floor / wall / ceiling) work but miss specialty cases
# (kitchens with cabinetry, bathrooms with tile-clad walls, rooms with rugs
# on the floor). Multiple synonymous prompts per category gives the model
# many shots at recognizing the surface and we vote/merge the boxes.
SURFACE_PROMPTS: dict[str, list[str]] = {
    "floor":   ["floor", "tile floor", "wood floor", "hardwood floor",
                "marble floor", "tiled floor", "carpet", "rug",
                "stone floor", "concrete floor"],
    "wall":    ["wall", "painted wall", "tile wall", "tiled wall",
                "brick wall", "wallpapered wall", "wood paneling",
                "kitchen backsplash", "stone wall"],
    "ceiling": ["ceiling", "painted ceiling", "white ceiling",
                "wood ceiling", "drop ceiling", "vaulted ceiling",
                "beam ceiling", "tin ceiling"],
}


def segment_surfaces(
    image_rgb: np.ndarray,
    surfaces: list[str] | None = None,
    box_threshold: float = 0.18,
    text_threshold: float = 0.18,
) -> dict[str, np.ndarray]:
    """
    Detect and mask the requested room surfaces using GroundingDINO + SAM2.

    Parameters
    ----------
    image_rgb : HxWx3 uint8 RGB
    surfaces  : list of surface names to detect, default ["floor","wall","ceiling"]
    box_threshold : GroundingDINO box confidence threshold (lowered to 0.18
                    so cluttered scenes still surface a hit; we filter false
                    positives with SAM2's mask quality + GrabCut later)
    text_threshold: GroundingDINO text matching threshold

    Returns
    -------
    dict mapping surface name → HxW uint8 mask (0 or 255).
    Only surfaces where GroundingDINO found at least one box are included.
    """
    if not is_available():
        raise RuntimeError(
            "Grounded-SAM2 not available. "
            "Run: pip install git+https://github.com/facebookresearch/sam2.git"
        )

    _lazy_load()

    if surfaces is None:
        surfaces = ["floor", "wall", "ceiling"]

    H, W = image_rgb.shape[:2]
    pil_image = Image.fromarray(image_rgb)

    # Build the full prompt by concatenating the synonym list for each
    # requested surface. Keep a reverse-lookup so we can map detected labels
    # back to the canonical surface name.
    all_phrases: list[str] = []
    phrase_to_surface: dict[str, str] = {}
    for s in surfaces:
        synonyms = SURFACE_PROMPTS.get(s, [s])
        for p in synonyms:
            all_phrases.append(p)
            phrase_to_surface[p.lower()] = s
    text_prompt = " . ".join(all_phrases) + " ."

    inputs = _dino_processor(images=pil_image, text=text_prompt, return_tensors="pt")
    # Move inputs to same device as model
    device = next(_dino_model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with _torch.no_grad():
        outputs = _dino_model(**inputs)

    # Newer transformers (>=4.45) renamed `box_threshold` → `threshold`.
    try:
        results = _dino_processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(H, W)],
        )[0]
    except TypeError:
        results = _dino_processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[(H, W)],
        )[0]

    # Group detected boxes by canonical surface name using the synonym map.
    boxes_by_surface: dict[str, list[list[float]]] = {s: [] for s in surfaces}
    for label, box in zip(results["labels"], results["boxes"]):
        ll = label.lower().strip()
        matched: str | None = None
        # Exact-phrase match first
        if ll in phrase_to_surface:
            matched = phrase_to_surface[ll]
        else:
            # Substring match — handles GroundingDINO's tendency to return
            # the longest matching span ("painted wall" vs "wall").
            for phrase, surface in phrase_to_surface.items():
                if phrase in ll or ll in phrase:
                    matched = surface
                    break
            if matched is None:
                # Final fallback: canonical surface names as tokens.
                for surface in surfaces:
                    if surface in ll:
                        matched = surface
                        break
        if matched:
            boxes_by_surface[matched].append(box.tolist())

    logger.info(
        "GroundingDINO detections: %s",
        {k: len(v) for k, v in boxes_by_surface.items()},
    )

    # SAM2: generate masks from boxes
    with _torch.inference_mode():
        _sam_predictor.set_image(image_rgb)

        result_masks: dict[str, np.ndarray] = {}
        for surface, boxes in boxes_by_surface.items():
            if not boxes:
                continue
            boxes_np = np.array(boxes, dtype=np.float32)  # (N, 4) xyxy
            masks, scores, _ = _sam_predictor.predict(
                box=boxes_np,
                multimask_output=False,
            )
            # masks: (N, 1, H, W) or (N, H, W) depending on SAM2 version
            if masks.ndim == 4:
                masks = masks[:, 0, :, :]  # (N, H, W)
            combined = masks.any(axis=0).astype(np.uint8) * 255
            result_masks[surface] = combined

    return result_masks


def segment_surfaces_with_fallback(
    image_rgb: np.ndarray,
    surfaces: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """
    Try Grounded-SAM2 first; fall back to Mask2Former for any surface
    Grounded-SAM2 didn't detect (low-confidence scenes like cluttered
    kitchens often only return a subset). Always returns the union.
    """
    requested = surfaces or ["floor", "wall", "ceiling"]
    result: dict[str, np.ndarray] = {}

    if is_available():
        try:
            result = segment_surfaces(image_rgb, requested)
        except Exception as exc:
            logger.warning("Grounded-SAM2 failed (%s) — falling back to Mask2Former for all surfaces.", exc)

    missing = [s for s in requested if s not in result]
    if missing:
        logger.info("Mask2Former fallback for missing surfaces: %s", missing)
        from app.services import semantic_service as sem
        semantic_ids = sem._infer(
            Image.fromarray(image_rgb), image_rgb.shape[:2]
        )
        for surface in missing:
            try:
                mask = sem.surface_class_mask(semantic_ids, surface).astype(np.uint8) * 255
                if mask.any():
                    result[surface] = mask
            except ValueError:
                pass

    return result
