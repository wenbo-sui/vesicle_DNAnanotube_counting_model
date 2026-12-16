"""3D geometry generation: spherical vesicle confinement and Worm-Like Chain (WLC) DNA nanotubes."""

from dataclasses import dataclass
import numpy as np


@dataclass
class SimulatedVesicleSample:
    """Container for ground-truth 3D vesicle and DNA nanotube coordinates."""

    vesicle_center_um: np.ndarray
    vesicle_radius_um: float
    nanotube_curves_um: list[np.ndarray]  # List of (N_i, 3) arrays in (z, y, x) um
    true_lengths_um: list[float]

    @property
    def true_count(self) -> int:
        return len(self.nanotube_curves_um)
