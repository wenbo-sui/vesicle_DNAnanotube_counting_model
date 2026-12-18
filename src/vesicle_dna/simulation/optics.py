"""3D microscope Point Spread Function (PSF) modeling and focal-plane image formation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from scipy.signal import fftconvolve
from scipy.special import j0


@lru_cache(maxsize=16)
def build_psf_3d(
    voxel_size_um: tuple[float, float, float],
    numerical_aperture: float = 1.30,
    wavelength_um: float = 0.525,
    refractive_index: float = 1.333,
    modality: str = "widefield",
    spherical_aberration: float = 0.15,
    half_size_z: int = 10,
    half_size_xy: int = 21,
) -> np.ndarray:
    """Compute a physically grounded 3D scalar diffraction PSF kernel (Kz, Ky, Kx).

    Uses radial pupil integration (Born-Wolf / Gibson-Lanni defocus phase):
        h(r, z) = | int_0^1 J_0(k * NA * rho * r) * exp(i * k * n * z * cos(theta) + i * sph * rho^4) rho d_rho |^2
    In widefield mode, out-of-focus planes spread into realistic defocus rings while conserving planar energy;
    in confocal mode, the squared detection pinhole response provides axial optical sectioning.
    """
    dz, dy, dx = voxel_size_um
    na = min(float(numerical_aperture), 0.97 * float(refractive_index))
    n_med = float(refractive_index)
    k0 = 2.0 * np.pi / float(wavelength_um)

    z_coords = np.arange(-half_size_z, half_size_z + 1, dtype=np.float64) * dz
    y_coords = np.arange(-half_size_xy, half_size_xy + 1, dtype=np.float64) * dy
    x_coords = np.arange(-half_size_xy, half_size_xy + 1, dtype=np.float64) * dx

    yy, xx = np.meshgrid(y_coords, x_coords, indexing="ij")
    rr_2d = np.sqrt(yy ** 2 + xx ** 2)
    r_max = float(rr_2d.max()) + max(dy, dx)

    # 1D radial lookup table for fast pupil Hankel transform
    num_r = max(128, int(np.ceil(r_max / (0.25 * min(dy, dx)))))
    r_grid = np.linspace(0.0, r_max, num_r, dtype=np.float64)

    num_rho = 96
    rho = np.linspace(0.0, 1.0, num_rho, dtype=np.float64)
    d_rho = rho[1] - rho[0]

    # Precompute J_0(k0 * NA * r * rho) * rho, shape: (num_r, num_rho)
    bessel_term = j0(k0 * na * r_grid[:, None] * rho[None, :]) * rho[None, :]

    sin_ratio_sq = np.clip((na * rho / n_med) ** 2, 0.0, 0.9999)
    cos_theta = np.sqrt(1.0 - sin_ratio_sq)
    sph_phase = float(spherical_aberration) * (rho ** 4)

    kz = len(z_coords)
    ky, kx = rr_2d.shape
    psf = np.empty((kz, ky, kx), dtype=np.float64)

    for iz, z_val in enumerate(z_coords):
        defocus_phase = k0 * n_med * z_val * (cos_theta - 1.0) + sph_phase
        pupil = np.exp(1j * defocus_phase)
        # Trapezoidal integration over rho in [0, 1]
        weights = np.ones_like(rho)
        weights[0] = 0.5
        weights[-1] = 0.5
        field_r = (bessel_term * weights[None, :]) @ pupil * d_rho
        intensity_r = np.abs(field_r) ** 2
        if modality.lower() == "confocal":
            intensity_r = intensity_r ** 2

        slice_2d = np.interp(rr_2d.ravel(), r_grid, intensity_r).reshape(ky, kx)
        # Smooth radial taper near kernel border to prevent rectangular FFT truncation artifacts
        r_limit = min(abs(y_coords[-1]), abs(x_coords[-1]))
        taper = np.clip((r_limit - rr_2d) / max(1.5 * max(dy, dx), 1e-6), 0.0, 1.0)
        psf[iz] = slice_2d * (taper ** 2)

    if modality.lower() == "widefield":
        # Normalize so the in-focus central slice integrates to 1.0 (conserves planar widefield flux)
        center_sum = float(psf[half_size_z].sum())
        if center_sum > 0:
            psf /= center_sum * max(1, kz // 4)
    else:
        total_sum = float(psf.sum())
        if total_sum > 0:
            psf /= total_sum

    return psf.astype(np.float32)


def select_focal_slice(
    vesicle_center_um: np.ndarray,
    vesicle_radii_um: np.ndarray,
    grid_size: tuple[int, int, int],
    voxel_size_um: tuple[float, float, float],
    optics_cfg: dict[str, Any],
    rng: np.random.Generator,
) -> int:
    """Choose the focal plane Z-index for extracting the 2D input photograph."""
    d_dim = grid_size[0]
    dz = voxel_size_um[0]
    cz = float(vesicle_center_um[0])
    rz = float(vesicle_radii_um[0])

    mode = str(optics_cfg.get("focal_plane_mode", "bottom")).lower()
    offset_um = float(optics_cfg.get("focal_offset_um", 1.5))
    jitter_slices = int(optics_cfg.get("focal_jitter_slices", 1))

    if mode == "bottom":
        # Anchor near the bottom pole of the vesicle so the vesicle stays on z >= z_focus
        target_z_um = (cz - rz) + offset_um
    elif mode == "lower_hemisphere":
        # Focus inside the lower hemisphere where lower nanotubes are sharp while breaking +/-z symmetry
        target_z_um = cz - 0.35 * rz
    elif mode == "top":
        target_z_um = (cz + rz) - offset_um
    elif mode == "random_in_vesicle":
        target_z_um = float(rng.uniform(cz - 0.85 * rz, cz + 0.85 * rz))
    else:  # "equator" / "center"
        target_z_um = cz

    base_idx = int(round(target_z_um / dz - 0.5))
    if jitter_slices > 0:
        base_idx += int(rng.integers(-jitter_slices, jitter_slices + 1))

    return int(np.clip(base_idx, 0, d_dim - 1))


def apply_microscope_optics(
    fluorescence_3d: np.ndarray,
    voxel_size_um: tuple[float, float, float],
    optics_cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Convolve 3D fluorophore distribution with the 3D microscope PSF.

    Returns:
        optical_zstack_clean: (D, H, W) float32 noise-free optical Z-stack
        psf_3d: (Kz, Ky, Kx) float32 PSF kernel used
    """
    d_dim, h_dim, w_dim = fluorescence_3d.shape
    half_z = min(max(6, d_dim // 2 - 2), 14)
    half_xy = min(max(15, h_dim // 8), 29)

    psf_3d = build_psf_3d(
        voxel_size_um=tuple(round(float(v), 5) for v in voxel_size_um),
        numerical_aperture=round(float(optics_cfg.get("numerical_aperture", 1.30)), 4),
        wavelength_um=round(float(optics_cfg.get("emission_wavelength_um", 0.525)), 4),
        refractive_index=round(float(optics_cfg.get("refractive_index", 1.333)), 4),
        modality=str(optics_cfg.get("modality", "widefield")),
        half_size_z=half_z,
        half_size_xy=half_xy,
    )

    optical_zstack_clean = fftconvolve(fluorescence_3d, psf_3d, mode="same").astype(np.float32)
    np.maximum(optical_zstack_clean, 0.0, out=optical_zstack_clean)
    return optical_zstack_clean, psf_3d
