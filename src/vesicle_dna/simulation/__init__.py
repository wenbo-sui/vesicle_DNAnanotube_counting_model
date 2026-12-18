"""Simulation engine for spherical oleic acid vesicles and 3D WLC DNA nanotubes."""

from .generator import SimulatedTrainingSample, VesicleNanotubeSimulator
from .geometry import SimulatedVesicleGeometry, generate_confined_wlc_curve, simulate_vesicle_geometry
from .noise import NoisyImagingOutput, apply_camera_noise, robust_percentile_normalize
from .optics import apply_microscope_optics, build_psf_3d, select_focal_slice

__all__ = [
    "SimulatedTrainingSample",
    "VesicleNanotubeSimulator",
    "SimulatedVesicleGeometry",
    "generate_confined_wlc_curve",
    "simulate_vesicle_geometry",
    "NoisyImagingOutput",
    "apply_camera_noise",
    "robust_percentile_normalize",
    "apply_microscope_optics",
    "build_psf_3d",
    "select_focal_slice",
]
