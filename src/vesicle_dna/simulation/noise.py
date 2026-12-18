"""Fluorescence background, micelle debris, Poisson shot noise, and camera sCMOS readout noise models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class NoisyImagingOutput:
    """Simulated noisy microscope Z-stack and extracted 2D focal-plane photograph."""

    optical_zstack_norm: np.ndarray  # (D, H, W) float32 normalized in [0, 1]
    image_2d_norm: np.ndarray        # (H, W) float32 normalized in [0, 1] (model input)
    image_2d_uint16: np.ndarray      # (H, W) uint16 simulated raw 16-bit camera ADU frame
    peak_photons: float
    readout_sigma: float
    background_level: float


def _generate_uneven_illumination(
    shape_2d: tuple[int, int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate smooth widefield illumination falloff / vignetting across (H, W)."""
    h, w = shape_2d
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]

    cy = float(rng.uniform(-0.25, 0.25))
    cx = float(rng.uniform(-0.25, 0.25))
    falloff = float(rng.uniform(0.08, 0.28))

    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    field = np.exp(-falloff * r2).astype(np.float32)
    return field


def _generate_micelle_debris_2d(
    shape_2d: tuple[int, int],
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate faint out-of-focus/in-focus free micelle or unincorporated DNA puncta."""
    h, w = shape_2d
    debris = np.zeros(shape_2d, dtype=np.float32)
    for _ in range(count):
        py = int(rng.integers(4, h - 4))
        px = int(rng.integers(4, w - 4))
        amp = float(rng.uniform(0.08, 0.35))
        sigma = float(rng.uniform(1.0, 3.2))
        patch_r = int(np.ceil(3.0 * sigma))
        y0, y1 = max(0, py - patch_r), min(h, py + patch_r + 1)
        x0, x1 = max(0, px - patch_r), min(w, px + patch_r + 1)
        gy, gx = np.ogrid[y0:y1, x0:x1]
        spot = amp * np.exp(-0.5 * (((gy - py) ** 2 + (gx - px) ** 2) / (sigma ** 2)))
        debris[y0:y1, x0:x1] += spot.astype(np.float32)
    return gaussian_filter(debris, sigma=0.7).astype(np.float32)


def robust_percentile_normalize(
    arr: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.9,
) -> np.ndarray:
    """Percentile-normalize image or volume into [0, 1] float32 (robust to hot pixels & exposure)."""
    lo, hi = np.percentile(arr, [p_low, p_high])
    denom = max(float(hi - lo), 1e-5)
    normed = (arr.astype(np.float32) - float(lo)) / denom
    return np.clip(normed, 0.0, 1.0)


def apply_camera_noise(
    optical_zstack_clean: np.ndarray,
    focus_z_idx: int,
    has_nanotubes: bool,
    vesicle_center_um: np.ndarray,
    vesicle_radii_um: np.ndarray,
    voxel_size_um: tuple[float, float, float],
    noise_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> NoisyImagingOutput:
    """Add realistic uneven background, micelle specks, Poisson shot noise, and Gaussian readout noise."""
    d_dim, h_dim, w_dim = optical_zstack_clean.shape

    peak_photons = float(rng.uniform(*noise_cfg.get("peak_photons_range", [120.0, 650.0])))
    readout_sigma = float(rng.uniform(*noise_cfg.get("readout_sigma_range", [2.0, 6.0])))
    bg_level = float(rng.uniform(*noise_cfg.get("background_level_range", [0.05, 0.22])))

    # Preserve physical faintness for empty vesicles (N=0) instead of amplifying lumen glow to 1.0
    raw_peak = float(optical_zstack_clean.max())
    if has_nanotubes:
        scale_ref = max(raw_peak, 1e-5)
    else:
        scale_ref = max(raw_peak * 4.5, 0.25)

    signal_rel = optical_zstack_clean / scale_ref

    # Uneven background illumination across FOV
    illum_2d = _generate_uneven_illumination((h_dim, w_dim), rng)
    background_3d = (bg_level * illum_2d)[None, :, :]

    # Optional faint background micelle/dye specks
    if rng.uniform() < float(noise_cfg.get("debris_prob", 0.45)):
        c_min, c_max = noise_cfg.get("debris_count_range", [2, 12])
        n_debris = int(rng.integers(c_min, c_max + 1))
        debris_2d = _generate_micelle_debris_2d((h_dim, w_dim), n_debris, rng)
        background_3d = background_3d + (0.25 * debris_2d)[None, :, :]

    expected_photons = np.clip(peak_photons * (signal_rel + background_3d), 0.0, 1e6)

    # Poisson shot noise + Gaussian camera readout noise
    shot_counts = rng.poisson(expected_photons).astype(np.float32)
    noisy_photons = shot_counts + rng.normal(0.0, readout_sigma, size=expected_photons.shape).astype(np.float32)

    # Convert focal slice to realistic 16-bit camera ADU frame
    gain_adu = float(noise_cfg.get("camera_gain_adu", 12.0))
    baseline_adu = float(noise_cfg.get("camera_baseline_adu", 28000.0))
    focal_adu = np.clip(baseline_adu + gain_adu * noisy_photons[focus_z_idx], 0.0, 65535.0)
    image_2d_uint16 = np.round(focal_adu).astype(np.uint16)

    # Normalize 3D optical Z-stack and 2D input frame for neural network consumption
    optical_zstack_norm = robust_percentile_normalize(noisy_photons, p_low=1.0, p_high=99.95)
    image_2d_norm = robust_percentile_normalize(noisy_photons[focus_z_idx], p_low=1.0, p_high=99.9)

    # Optional circular ROI crop augmentation (to imitate circularly cropped single-vesicle images)
    circ_prob = float(noise_cfg.get("circular_crop_prob", 0.0))
    if circ_prob > 0.0 and rng.uniform() < circ_prob:
        _, dy, dx = voxel_size_um
        yy = (np.arange(h_dim, dtype=np.float32) + 0.5) * dy
        xx = (np.arange(w_dim, dtype=np.float32) + 0.5) * dx
        crop_r = 1.18 * max(float(vesicle_radii_um[1]), float(vesicle_radii_um[2]))
        dist2 = (yy[:, None] - float(vesicle_center_um[1])) ** 2 + (xx[None, :] - float(vesicle_center_um[2])) ** 2
        circ_mask = (dist2 <= crop_r ** 2).astype(np.float32)
        optical_zstack_norm = optical_zstack_norm * circ_mask[None, :, :]
        image_2d_norm = image_2d_norm * circ_mask
        image_2d_uint16 = (image_2d_uint16 * circ_mask.astype(np.uint16)).astype(np.uint16)

    return NoisyImagingOutput(
        optical_zstack_norm=optical_zstack_norm,
        image_2d_norm=image_2d_norm,
        image_2d_uint16=image_2d_uint16,
        peak_photons=peak_photons,
        readout_sigma=readout_sigma,
        background_level=bg_level,
    )
