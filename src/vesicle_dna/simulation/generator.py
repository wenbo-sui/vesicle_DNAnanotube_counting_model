"""End-to-end synthetic data generator for Vesicle + DNA Nanotube 2D/3D Z-stack training sets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .geometry import SimulatedVesicleGeometry, simulate_vesicle_geometry
from .noise import NoisyImagingOutput, apply_camera_noise
from .optics import apply_microscope_optics, select_focal_slice


@dataclass
class SimulatedTrainingSample:
    """Complete paired training sample: 2D micrograph, optical Z-stack, clean 3D targets, and labels."""

    sample_id: str
    image_2d: np.ndarray                 # (H, W) float32 in [0, 1], focal-plane 2D photograph
    image_2d_uint16: np.ndarray          # (H, W) uint16, raw 16-bit camera ADU frame
    optical_zstack: np.ndarray           # (D, H, W) float32 in [0, 1], simulated noisy optical Z-stack
    clean_zstack: np.ndarray             # (D, H, W) float32 in [0, 1], de-blurred 3D centerline heatmap
    multiplicity_field: np.ndarray       # (D, H, W) float32 >= 1.0, local strand multiplicity (1, 2, 3...)
    tangent_field: np.ndarray            # (3, D, H, W) float32, 3D unit tangent vector (tz, ty, tx)
    instance_mask: np.ndarray            # (D, H, W) uint16, 0=bg, 1..N=nanotube instance ID
    vesicle_mask: np.ndarray             # (D, H, W) uint8, {0, 1} 3D vesicle lumen mask
    nanotube_curves_um: list[np.ndarray] # List of (M_i, 3) float32 coords in (z, y, x) um
    metadata: dict[str, Any]             # Count, exact 3D lengths, focal slice, and physics params


class VesicleNanotubeSimulator:
    """Configurable simulator imitating oleic acid vesicles encapsulating 3D DNA nanotubes."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    @classmethod
    def from_yaml(cls, yaml_path: str | Path) -> "VesicleNanotubeSimulator":
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        return cls(cfg)

    def generate_sample(
        self,
        seed: int | None = None,
        sample_id: str = "sample_00000",
        override_count: int | None = None,
    ) -> SimulatedTrainingSample:
        """Generate one synthetic vesicle + DNA nanotube Z-stack sample."""
        rng = np.random.default_rng(seed)

        # 1. 3D Vesicle + Confined WLC DNA Nanotube Geometry
        geom: SimulatedVesicleGeometry = simulate_vesicle_geometry(
            self.config,
            rng=rng,
            override_count=override_count,
        )

        # 2. 3D Microscope Diffraction PSF Convolution & Focal Slice Selection
        optics_cfg = self.config.get("optics", {})
        optical_clean, _ = apply_microscope_optics(
            fluorescence_3d=geom.fluorescence_3d,
            voxel_size_um=geom.voxel_size_um,
            optics_cfg=optics_cfg,
        )
        focus_z_idx = select_focal_slice(
            vesicle_center_um=geom.vesicle_center_um,
            vesicle_radii_um=geom.vesicle_radii_um,
            grid_size=geom.grid_size,
            voxel_size_um=geom.voxel_size_um,
            optics_cfg=optics_cfg,
            rng=rng,
        )

        # 3. Uneven Illumination, Micelle Debris, Poisson Shot Noise & sCMOS Readout Noise
        noise_cfg = self.config.get("noise", {})
        noisy: NoisyImagingOutput = apply_camera_noise(
            optical_zstack_clean=optical_clean,
            focus_z_idx=focus_z_idx,
            has_nanotubes=(geom.true_count > 0),
            vesicle_center_um=geom.vesicle_center_um,
            vesicle_radii_um=geom.vesicle_radii_um,
            voxel_size_um=geom.voxel_size_um,
            noise_cfg=noise_cfg,
            rng=rng,
        )

        dz, dy, dx = geom.voxel_size_um
        focus_z_um = float((focus_z_idx + 0.5) * dz)

        metadata: dict[str, Any] = {
            "sample_id": sample_id,
            "seed": seed,
            "true_count": geom.true_count,
            "true_lengths_um": [round(val, 4) for val in geom.true_lengths_um],
            "total_length_um": round(geom.total_length_um, 4),
            "persistence_lengths_um": [round(val, 4) for val in geom.persistence_lengths_um],
            "vesicle_center_um": [round(float(v), 4) for v in geom.vesicle_center_um],
            "vesicle_radii_um": [round(float(v), 4) for v in geom.vesicle_radii_um],
            "grid_size": list(geom.grid_size),
            "voxel_size_um": [dz, dy, dx],
            "focus_z_idx": focus_z_idx,
            "focus_z_um": round(focus_z_um, 4),
            "modality": str(optics_cfg.get("modality", "widefield")),
            "peak_photons": round(noisy.peak_photons, 2),
            "readout_sigma": round(noisy.readout_sigma, 3),
            "background_level": round(noisy.background_level, 4),
        }

        return SimulatedTrainingSample(
            sample_id=sample_id,
            image_2d=noisy.image_2d_norm,
            image_2d_uint16=noisy.image_2d_uint16,
            optical_zstack=noisy.optical_zstack_norm,
            clean_zstack=geom.clean_zstack,
            multiplicity_field=geom.multiplicity_field,
            tangent_field=geom.tangent_field,
            instance_mask=geom.instance_mask,
            vesicle_mask=geom.vesicle_mask.astype(np.uint8),
            nanotube_curves_um=geom.nanotube_curves_um,
            metadata=metadata,
        )
