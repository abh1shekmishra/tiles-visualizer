"""
Room layout detection service — powered by LGT-Net (CVPR'22).

Replaces the previous HorizonNet pipeline. LGT-Net's MatterportLayout-trained
SWG-Transformer model predicts horizon-depth + room-height-ratio from a
1024×512 equirectangular panorama. We then post-process the per-column depth
into a Manhattan-aligned floor polygon, ray-cast per-surface masks against
that prism, and (optionally) intersect with Mask2Former semantics to carve
out furniture.

World convention (matches the frontend PanoramaViewer):
    theta = (px / W) * 2π          # 0 at left edge, increasing rightward
    phi   = (py / H) * π           # 0 at top, π at bottom
    ray   = (sin(phi)·sin(theta), cos(phi), sin(phi)·cos(theta))
    world = (x = east, y = up, z = forward / toward seam)

LGT-Net's internal convention differs from ours (lon = (u-0.5)·2π so u=0.5
is forward, not u=0), so we rotate its xyz output by 180° around the y-axis
when handing the polygon to the renderer.

Camera height prior: 1.6 m above the floor.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, Optional

import numpy as np
from PIL import Image

# --- Make vendored LGT-Net importable -------------------------------------

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
_LGT_DIR = os.path.join(_BACKEND_DIR, "vendor", "lgt_net")
if _LGT_DIR not in sys.path:
    sys.path.insert(0, _LGT_DIR)

DEFAULT_CKPT = os.path.join(_BACKEND_DIR, "ckpt", "lgt_net_mp3d.pkl")

# Lazy-loaded -------------------------------------------------------------

_torch = None
_LGT_Net = None
_post_process = None
_depth2xyz = None
_panoEdgeDetection = None
_rotatePanorama = None

_loaded_model = None
_loaded_ckpt_path: Optional[str] = None
_device = None


def _lazy_import():
    global _torch, _LGT_Net, _post_process, _depth2xyz
    global _panoEdgeDetection, _rotatePanorama, _device
    if _torch is not None:
        return
    import torch  # type: ignore
    from models.lgt_net import LGT_Net  # type: ignore
    from postprocessing.post_process import post_process  # type: ignore
    from utils.conversion import depth2xyz  # type: ignore
    from preprocessing.pano_lsd_align import panoEdgeDetection, rotatePanorama  # type: ignore

    _torch = torch
    _LGT_Net = LGT_Net
    _post_process = post_process
    _depth2xyz = depth2xyz
    _panoEdgeDetection = panoEdgeDetection
    _rotatePanorama = rotatePanorama
    _device = "cuda" if torch.cuda.is_available() else "cpu"


# --- VP alignment ---------------------------------------------------------

def align_panorama(pano_rgb: np.ndarray, q_error: float = 0.7, refine_iter: int = 3) -> np.ndarray:
    """VP-align an equirectangular panorama. Uses LGT-Net's vendored copy of
    the LayoutNet preprocessing pipeline. In/out: uint8 RGB at any resolution.
    """
    _lazy_import()
    small = np.array(
        Image.fromarray(pano_rgb).resize((1024, 512), Image.BICUBIC)
    )[..., :3]
    _, vp, _, _, _, _, _ = _panoEdgeDetection(
        small, qError=q_error, refineIter=refine_iter
    )
    aligned = _rotatePanorama(pano_rgb.astype(np.float32) / 255.0, vp[2::-1])
    return np.clip(aligned * 255.0, 0, 255).astype(np.uint8)


# --- Model load -----------------------------------------------------------

# MatterportLayout config (from vendor/lgt_net/src/config/mp3d.yaml)
_MP3D_MODEL_ARGS = dict(
    backbone="resnet50",
    decoder_name="SWG_Transformer",
    win_size=16,
    rpe="lr_parameter_mirror",
    dropout=0.0,
    depth=8,
    output_name="LGT",
)


def _get_model(ckpt_path: str):
    global _loaded_model, _loaded_ckpt_path
    _lazy_import()
    if _loaded_model is not None and _loaded_ckpt_path == ckpt_path:
        return _loaded_model

    net = _LGT_Net(ckpt_dir=None, **_MP3D_MODEL_ARGS)
    ckpt = _torch.load(ckpt_path, map_location=_device, weights_only=False)
    state = ckpt["net"] if isinstance(ckpt, dict) and "net" in ckpt else ckpt
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing:
        print(f"[layout] LGT-Net missing keys: {len(missing)} (first: {missing[:3]})")
    if unexpected:
        print(f"[layout] LGT-Net unexpected keys: {len(unexpected)} (first: {unexpected[:3]})")
    net.to(_device).eval()

    _loaded_model = net
    _loaded_ckpt_path = ckpt_path
    return net


# --- Result type ----------------------------------------------------------

@dataclass
class LayoutResult:
    width_m: float
    depth_m: float
    height_m: float
    rotation_rad: float
    floor_polygon_m: list      # [[x, z], ...] in meters, frontend convention
    camera_height_m: float
    num_walls: int


# --- LGT-Net inference ---------------------------------------------------

def simplify_floor_polygon(
    poly: np.ndarray,
    min_edge_m: float = 0.30,
    angle_tol_rad: float = np.deg2rad(8),
) -> np.ndarray:
    """Clean up over-segmented floor polygons from LGT-Net's manhattan
    post-processing. Two passes, each repeating until stable:

      1. Remove a vertex if the angle at that vertex is nearly 180° (the
         two adjacent edges are essentially collinear).
      2. Remove the shorter neighbour of any edge below `min_edge_m` — small
         alcove/jog artifacts that came from depth noise, not real geometry.

    Always keeps at least 4 vertices.
    """
    pts = [tuple(p) for p in poly]
    if len(pts) <= 4:
        return np.asarray(pts, dtype=np.float64)

    def edge_len(a, b):
        return float(np.hypot(b[0] - a[0], b[1] - a[1]))

    def angle_at(prev, here, nxt):
        # angle between (prev→here) and (here→nxt). Returns π when collinear.
        ax, ay = here[0] - prev[0], here[1] - prev[1]
        bx, by = nxt[0] - here[0], nxt[1] - here[1]
        la, lb = float(np.hypot(ax, ay)), float(np.hypot(bx, by))
        if la < 1e-9 or lb < 1e-9:
            return np.pi
        cos_t = (ax * bx + ay * by) / (la * lb)
        cos_t = max(-1.0, min(1.0, cos_t))
        return float(np.arccos(cos_t))

    # Pass 1 — drop near-collinear vertices.
    changed = True
    while changed and len(pts) > 4:
        changed = False
        for i in range(len(pts)):
            prev = pts[i - 1]
            here = pts[i]
            nxt = pts[(i + 1) % len(pts)]
            turn = angle_at(prev, here, nxt)
            # Collinear if the turn angle is ~0 (straight through)
            if turn < angle_tol_rad:
                del pts[i]
                changed = True
                break

    # Pass 2 — drop a vertex from any short edge (keep the one whose other
    # neighbour edge is longer, i.e. delete the more-redundant endpoint).
    changed = True
    while changed and len(pts) > 4:
        changed = False
        for i in range(len(pts)):
            a = pts[i]
            b = pts[(i + 1) % len(pts)]
            if edge_len(a, b) < min_edge_m:
                # Remove whichever endpoint has a shorter OTHER edge —
                # that's the artifact corner, the other is the real corner.
                len_before_a = edge_len(pts[i - 1], a)
                len_after_b = edge_len(b, pts[(i + 2) % len(pts)])
                if len_before_a < len_after_b:
                    del pts[i]
                else:
                    del pts[(i + 1) % len(pts)]
                changed = True
                break

    return np.asarray(pts, dtype=np.float64)


def detect_layout(
    panorama_path: str,
    ckpt_path: str = DEFAULT_CKPT,
    camera_height_m: float = 1.6,
    post_processing: str = "manhattan",
):
    """Run LGT-Net on a panorama. Returns (floor_polygon_m, room_height_m,
    raw_depth, raw_ratio) where:
      - floor_polygon_m is an (N, 2) array of (x, z) floor corners in meters,
        in the frontend's world convention.
      - room_height_m is total room height in meters (floor→ceiling).
    """
    _lazy_import()

    img = Image.open(panorama_path).convert("RGB")
    if img.size != (1024, 512):
        img = img.resize((1024, 512), Image.BICUBIC)
    arr = np.array(img).astype(np.float32) / 255.0  # (H, W, 3)
    x = _torch.from_numpy(arr.transpose(2, 0, 1)[None]).to(_device)

    net = _get_model(ckpt_path)
    with _torch.no_grad():
        dt = net(x)

    depth = dt["depth"].cpu().numpy()           # (1, 256)
    ratio = float(dt["ratio"].cpu().numpy()[0, 0])

    # Post-process per-column depth → Manhattan-aligned floor corners.
    # Output: (1, N, 3) with y == plan_y == 1 (LGT's normalised floor depth).
    processed_xyz = _post_process(np.abs(depth), type_name=post_processing)
    lgt_xz = processed_xyz[0][:, ::2]           # (N, 2) — x, z at floor

    # Convert LGT's azimuth convention (u=0.5 forward) to ours (u=0 forward):
    # rotate 180° around y-axis → (x, z) → (-x, -z).
    floor_polygon_norm = -lgt_xz                 # (N, 2)

    # LGT's plan_y=1 is unit-floor distance; scale to meters by camera height.
    floor_polygon_m = floor_polygon_norm * camera_height_m

    # Drop tiny jogs / collinear vertices that came from depth noise.
    floor_polygon_m = simplify_floor_polygon(floor_polygon_m)

    # ratio = ceil_height_above_camera / camera_height
    room_height_m = camera_height_m * (1.0 + ratio)

    return floor_polygon_m, float(room_height_m), depth[0].tolist(), ratio


# --- Geometry helpers (unchanged from the HorizonNet pipeline) ------------

def _bbox_metrics(floor_polygon: np.ndarray):
    """Tightest oriented bounding box for a floor polygon (width, depth, rotation)."""
    N = len(floor_polygon)
    best = None
    for i in range(N):
        p1 = floor_polygon[i]
        p2 = floor_polygon[(i + 1) % N]
        theta = float(np.arctan2(p2[1] - p1[1], p2[0] - p1[0]))
        c, s = np.cos(-theta), np.sin(-theta)
        R = np.array([[c, -s], [s, c]])
        rotated = floor_polygon @ R.T
        xs, ys = rotated[:, 0], rotated[:, 1]
        w = float(xs.max() - xs.min())
        d = float(ys.max() - ys.min())
        area = w * d
        if best is None or area < best[0]:
            best = (area, w, d, theta)
    _, w, d, theta = best
    return w, d, theta


def _point_in_poly(xs: np.ndarray, ys: np.ndarray, poly: np.ndarray) -> np.ndarray:
    N = len(poly)
    inside = np.zeros(xs.shape, dtype=bool)
    j = N - 1
    for i in range(N):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > ys) != (yj > ys)) & (
            xs < (xj - xi) * (ys - yi) / (yj - yi + 1e-12) + xi
        )
        inside ^= cond
        j = i
    return inside


def render_masks(
    floor_polygon: np.ndarray,
    room_height_m: float,
    camera_height_m: float = 1.6,
    out_size=(4096, 2048),
) -> Dict[str, np.ndarray]:
    """Ray-cast an equirectangular map against the prism room. Returns
    uint8 masks for floor, ceiling, wall_0, ..., wall_{N-1}."""
    W, H = out_size
    poly = np.asarray(floor_polygon, dtype=np.float64)
    N = len(poly)

    floor_y = -camera_height_m
    ceil_y = room_height_m - camera_height_m

    px = np.arange(W)
    py = np.arange(H)
    theta = ((px + 0.5) / W) * 2.0 * np.pi
    phi = ((py + 0.5) / H) * np.pi
    sin_phi = np.sin(phi)[:, None]
    cos_phi = np.cos(phi)[:, None]
    sin_t = np.sin(theta)[None, :]
    cos_t = np.cos(theta)[None, :]

    dx = sin_phi * sin_t
    dy = np.broadcast_to(cos_phi, (H, W))
    dz = sin_phi * cos_t

    t_best = np.full((H, W), np.inf, dtype=np.float64)
    label = np.zeros((H, W), dtype=np.int32)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_floor = floor_y / dy
    hx = t_floor * dx
    hz = t_floor * dz
    valid = (t_floor > 1e-6) & np.isfinite(t_floor) & _point_in_poly(hx, hz, poly)
    upd = valid & (t_floor < t_best)
    t_best = np.where(upd, t_floor, t_best)
    label = np.where(upd, 1, label)

    with np.errstate(divide="ignore", invalid="ignore"):
        t_ceil = ceil_y / dy
    hx = t_ceil * dx
    hz = t_ceil * dz
    valid = (t_ceil > 1e-6) & np.isfinite(t_ceil) & _point_in_poly(hx, hz, poly)
    upd = valid & (t_ceil < t_best)
    t_best = np.where(upd, t_ceil, t_best)
    label = np.where(upd, 2, label)

    for i in range(N):
        P1 = poly[i]
        P2 = poly[(i + 1) % N]
        ex = P2[0] - P1[0]
        ez = P2[1] - P1[1]
        det = ex * dz - ez * dx
        with np.errstate(divide="ignore", invalid="ignore"):
            safe = np.where(np.abs(det) < 1e-12, 1e-12, det)
            t_w = (ex * P1[1] - ez * P1[0]) / safe
            s_w = (dx * P1[1] - dz * P1[0]) / safe
        hit_y = t_w * dy
        valid = (
            (t_w > 1e-6)
            & np.isfinite(t_w)
            & (s_w > -1e-6) & (s_w < 1.0 + 1e-6)
            & (hit_y > floor_y - 1e-3) & (hit_y < ceil_y + 1e-3)
        )
        upd = valid & (t_w < t_best)
        t_best = np.where(upd, t_w, t_best)
        label = np.where(upd, 3 + i, label)

    masks = {
        "floor":   ((label == 1).astype(np.uint8) * 255),
        "ceiling": ((label == 2).astype(np.uint8) * 255),
    }
    for i in range(N):
        masks[f"wall_{i}"] = (label == 3 + i).astype(np.uint8) * 255
    return masks


def _apply_semantic_refinement(
    masks: Dict[str, np.ndarray],
    semantic_ids: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Intersect each geometry mask with Mask2Former semantics to carve out
    occluders (furniture, windows, etc.). Identical logic to the previous
    HorizonNet pipeline — see git history for explanation.
    """
    from app.services import semantic_service as sem

    if semantic_ids.shape != masks["floor"].shape:
        import cv2
        h, w = masks["floor"].shape
        semantic_ids = cv2.resize(
            semantic_ids.astype(np.int32), (w, h), interpolation=cv2.INTER_NEAREST
        ).astype(np.uint16)

    sem_wall = sem.surface_class_mask(semantic_ids, "wall")
    sem_floor = sem.surface_class_mask(semantic_ids, "floor")
    sem_ceiling = sem.surface_class_mask(semantic_ids, "ceiling")
    occluder = sem.occluder_mask_from_ids(semantic_ids, dilate_px=6)

    out: Dict[str, np.ndarray] = {}
    for name, mask in masks.items():
        geom_bool = mask > 128

        if name == "floor":
            allow = sem_floor
            other_arch = sem_wall | sem_ceiling
        elif name == "ceiling":
            allow = sem_ceiling
            other_arch = sem_wall | sem_floor
        elif name.startswith("wall_"):
            allow = sem_wall
            other_arch = sem_floor | sem_ceiling
        else:
            out[name] = mask
            continue

        refined = geom_bool & (allow | (~occluder & ~other_arch))
        refined &= ~occluder

        geom_area = int(geom_bool.sum())
        refined_area = int(refined.sum())
        if geom_area > 0 and refined_area < 0.01 * geom_area:
            out[name] = mask
        else:
            out[name] = (refined.astype(np.uint8) * 255)
    return out


# --- Top-level driver ----------------------------------------------------

def detect_and_render(
    panorama_path: str,
    out_dir: str,
    ckpt_path: str = DEFAULT_CKPT,
    camera_height_m: float = 1.6,
    out_size=(4096, 2048),
    force_cuboid: bool = True,          # ignored — kept for back-compat
    align: bool = True,
    semantic_refine: bool = True,
    progress_fn=None,
) -> LayoutResult:
    def _prog(step: str, pct: int = 0):
        if progress_fn:
            progress_fn(step, pct)

    os.makedirs(out_dir, exist_ok=True)

    if align:
        _prog("Aligning panorama (vanishing-point detection)…", 5)
        src = np.array(Image.open(panorama_path).convert("RGB"))
        aligned = align_panorama(src)
        Image.fromarray(aligned).save(panorama_path, quality=92)

    _prog("Running LGT-Net room-layout detection…", 20)
    floor_polygon, room_height, depth_list, ratio = detect_layout(
        panorama_path, ckpt_path, camera_height_m
    )
    width_m, depth_m, rotation = _bbox_metrics(floor_polygon)

    _prog("Ray-casting floor / ceiling / wall masks…", 45)
    masks = render_masks(floor_polygon, room_height, camera_height_m, out_size)

    semantic_ids = None
    if semantic_refine:
        _prog("Running Mask2Former semantic refinement (removes furniture, windows…)…", 55)
        try:
            from app.services import semantic_service as sem
            pano_rgb = np.array(
                Image.open(panorama_path).convert("RGB").resize(out_size, Image.BICUBIC)
            )
            semantic_ids = sem.segment_pano(pano_rgb)
            sem.save_debug_overlay(
                pano_rgb, semantic_ids, os.path.join(out_dir, "debug_semantic.jpg")
            )
            masks = _apply_semantic_refinement(masks, semantic_ids)
        except Exception as exc:
            print(f"[layout] semantic refinement skipped: {exc}")

    _prog("Saving masks to disk…", 90)
    for name, mask in masks.items():
        Image.fromarray(mask, mode="L").save(
            os.path.join(out_dir, f"mask_{name}.png"),
            optimize=True,
        )

    colors = [
        (200, 100, 50), (50, 100, 200),
        (50, 200, 50), (200, 200, 50),
        (200, 50, 200), (50, 200, 200),
        (255, 128, 0), (0, 255, 128),
    ]
    dbg = np.zeros((out_size[1], out_size[0], 3), dtype=np.uint8)
    for idx, (name, mask) in enumerate(masks.items()):
        c = colors[idx % len(colors)]
        dbg[mask > 128] = c
    Image.fromarray(dbg).save(os.path.join(out_dir, "debug_masks.jpg"), quality=85)

    result = LayoutResult(
        width_m=width_m,
        depth_m=depth_m,
        height_m=room_height,
        rotation_rad=rotation,
        floor_polygon_m=floor_polygon.tolist(),
        camera_height_m=camera_height_m,
        num_walls=len(floor_polygon),
    )

    layout_data = {
        **asdict(result),
        "lgt_net": {"depth": depth_list, "ratio": ratio},
    }
    with open(os.path.join(out_dir, "layout.json"), "w") as f:
        json.dump(layout_data, f, indent=2)

    _prog("Done", 100)
    return result
