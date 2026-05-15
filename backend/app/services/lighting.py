from __future__ import annotations

import cv2
import numpy as np


def extract_lightmap(
    image: np.ndarray,
    mask: np.ndarray,
    blur_sigma: int = 15,  # kept for API compatibility, ignored
) -> np.ndarray:
    """
    Extract a physically-motivated illumination map from the masked region.

    Multi-scale Retinex decomposition:
        illumination = geometric mean of Gaussian responses at σ = 8, 24, 72
    This separates lighting variation from surface reflectance far better than
    a single-scale blur (which retains texture structure at small σ or smears
    shadow edges at large σ).

    The returned uint8 map is normalized so that the median lit pixel = 128.
    Apply as a multiply blend: result_RGB = tile_RGB * (map / 128).
    Values < 128 are in shadow; values > 128 are in direct light / near a
    window.  A pure white (255) region is ~2× brighter than average.
    """
    h, w = image.shape[:2]

    if not mask.any():
        return np.full((h, w), 128, dtype=np.uint8)

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # Multi-scale illumination field (MSR geometric mean).
    # Large σ captures global light direction; medium σ preserves cast shadows;
    # small σ keeps contact shadows and ambient-occlusion at corners.
    eps = 1e-3
    log_illum = np.zeros_like(gray)
    for sigma in (8, 24, 72):
        ksize = sigma * 6 + 1  # 99.7 % of Gaussian energy
        blurred = cv2.GaussianBlur(gray + eps, (ksize, ksize), sigma)
        log_illum += np.log(blurred)
    log_illum /= 3.0
    illum = np.exp(log_illum)

    # Normalize: median of the masked region → 128 so neutral surfaces are
    # unaffected and shadows/highlights are proportional departures.
    masked_vals = illum[mask]
    median_val = float(np.median(masked_vals))
    if median_val < 1e-3:
        median_val = 1e-3

    lightmap = (illum / median_val) * 128.0
    lightmap = np.clip(lightmap, 0, 255).astype(np.uint8)

    result = np.full((h, w), 128, dtype=np.uint8)
    result[mask] = lightmap[mask]
    return result


def extract_specular_map(
    image: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Detect specular highlights: pixels that are bright AND low-saturation.

    A bright, desaturated region is almost certainly a specular highlight
    (mirror reflection of a light source) rather than a bright diffuse patch.

    Returns an HW uint8 map where 255 = definite specular, 0 = diffuse.
    Values are clamped proportionally so the caller can blend.
    """
    h, w = image.shape[:2]
    if not mask.any():
        return np.zeros((h, w), dtype=np.uint8)

    # Convert to HLS for clean brightness / saturation separation.
    hls = cv2.cvtColor(image, cv2.COLOR_RGB2HLS).astype(np.float32)
    lum = hls[:, :, 1]   # 0..255
    sat = hls[:, :, 2]   # 0..255

    masked_lum = lum[mask]
    mean_lum = float(np.mean(masked_lum))
    bright_thresh = mean_lum * 1.5

    # Specular = bright (> 1.5× mean) AND unsaturated (< 30 out of 255)
    specular_raw = ((lum > bright_thresh) & (sat < 30)).astype(np.float32)

    # Soft ramp: scale strength by how bright and how unsaturated
    brightness_excess = np.clip((lum - bright_thresh) / (mean_lum * 0.5), 0, 1)
    desaturation = np.clip(1.0 - sat / 30.0, 0, 1)
    specular_strength = specular_raw * brightness_excess * desaturation

    result = np.zeros((h, w), dtype=np.uint8)
    result[mask] = np.clip(specular_strength[mask] * 255, 0, 255).astype(np.uint8)
    return result


def extract_light_color(
    image: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float, float]:
    """
    Estimate the dominant light color cast from the brightest pixels in the mask.

    Returns an (R, G, B) multiplier triplet normalized so that the mean channel = 1.0.
    Example: warm tungsten light → (1.08, 1.0, 0.85); daylight → (0.95, 1.0, 1.06).
    """
    if not mask.any():
        return 1.0, 1.0, 1.0

    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    thresh = float(np.percentile(gray[mask], 80))  # top 20 % of pixels

    bright_mask = mask & (gray > thresh)
    if not bright_mask.any():
        return 1.0, 1.0, 1.0

    r_mean = float(image[:, :, 0][bright_mask].mean())
    g_mean = float(image[:, :, 1][bright_mask].mean())
    b_mean = float(image[:, :, 2][bright_mask].mean())

    channel_mean = (r_mean + g_mean + b_mean) / 3.0
    if channel_mean < 1e-3:
        return 1.0, 1.0, 1.0

    return r_mean / channel_mean, g_mean / channel_mean, b_mean / channel_mean
