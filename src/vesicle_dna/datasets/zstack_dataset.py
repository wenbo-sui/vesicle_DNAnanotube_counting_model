"""PyTorch Dataset for offline (.npz) or on-the-fly simulated 2D image -> 3D Z-stack training pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from vesicle_dna.simulation.generator import VesicleNanotubeSimulator
from vesicle_dna.utils.io import load_training_sample_npz


def _apply_3d_spatial_augmentation(
    image_2d: np.ndarray,
    clean_zstack: np.ndarray,
    vesicle_mask: np.ndarray,
    tangent_field: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply synchronized random flips and 90-deg XY rotations while transforming 3D tangent vectors."""
    img = image_2d
    cln = clean_zstack
    ves = vesicle_mask
    tan = tangent_field.copy() if tangent_field is not None else None

    # Random flip along Y (axis -2)
    if rng.uniform() < 0.5:
        img = np.flip(img, axis=0)
        cln = np.flip(cln, axis=1)
        ves = np.flip(ves, axis=1)
        if tan is not None:
            tan = np.flip(tan, axis=2)
            tan[1] = -tan[1]  # Negate ty component

    # Random flip along X (axis -1)
    if rng.uniform() < 0.5:
        img = np.flip(img, axis=1)
        cln = np.flip(cln, axis=2)
        ves = np.flip(ves, axis=2)
        if tan is not None:
            tan = np.flip(tan, axis=3)
            tan[2] = -tan[2]  # Negate tx component

    # Random 90-degree rotation k in {0, 1, 2, 3} in the (Y, X) plane
    k = int(rng.integers(0, 4))
    if k > 0:
        img = np.rot90(img, k=k, axes=(0, 1))
        cln = np.rot90(cln, k=k, axes=(1, 2))
        ves = np.rot90(ves, k=k, axes=(1, 2))
        if tan is not None:
            tan = np.rot90(tan, k=k, axes=(2, 3))
            # np.rot90(axes=(Y, X), k=1) maps new_Y = old_X, new_X = -old_Y -> (ty', tx') = (-tx, ty)
            for _ in range(k):
                old_ty = tan[1].copy()
                old_tx = tan[2].copy()
                tan[1] = -old_tx
                tan[2] = old_ty

    return (
        np.ascontiguousarray(img),
        np.ascontiguousarray(cln),
        np.ascontiguousarray(ves),
        np.ascontiguousarray(tan) if tan is not None else None,
    )


class VesicleZStackDataset(Dataset):
    """PyTorch Dataset returning paired 2D micrograph input and 3D Z-stack reconstruction targets.

    Supports both:
      1. Offline pre-generated `.npz` directory (`data_dir="data/simulated/train"`)
      2. On-the-fly simulation (`simulator=VesicleNanotubeSimulator(...)`, `virtual_length=4000`)
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        simulator: VesicleNanotubeSimulator | None = None,
        virtual_length: int = 1000,
        augment: bool = False,
        random_focal_slice_prob: float = 0.0,
        base_seed: int = 42,
    ) -> None:
        if data_dir is None and simulator is None:
            raise ValueError("Provide either `data_dir` (offline .npz folder) or `simulator` (on-the-fly).")

        self.simulator = simulator
        self.augment = augment
        self.random_focal_slice_prob = float(random_focal_slice_prob)
        self.base_seed = int(base_seed)

        if data_dir is not None:
            self.files = sorted(Path(data_dir).glob("*.npz"))
            if not self.files:
                raise FileNotFoundError(f"No .npz samples found in {data_dir}")
        else:
            self.files = []
        self.virtual_length = int(virtual_length)

    def __len__(self) -> int:
        return len(self.files) if self.files else self.virtual_length

    def __getitem__(self, index: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.base_seed + index * 10007 + np.random.randint(0, 10000))

        if self.files:
            loaded = load_training_sample_npz(self.files[index])
            img_2d = loaded["image_2d"]
            clean_3d = loaded["clean_zstack"]
            ves_3d = loaded["vesicle_mask"]
            tan_3d = loaded.get("tangent_field")
            meta = loaded["metadata"]
            focus_z_idx = int(meta["focus_z_idx"])

            # Optional focal-slice augmentation using stored optical_zstack
            if (
                self.random_focal_slice_prob > 0.0
                and "optical_zstack" in loaded
                and rng.uniform() < self.random_focal_slice_prob
            ):
                opt_3d = loaded["optical_zstack"]
                ves_z = np.where(ves_3d.sum(axis=(1, 2)) > 0)[0]
                if ves_z.size > 0:
                    focus_z_idx = int(rng.choice(ves_z))
                else:
                    focus_z_idx = int(rng.integers(0, opt_3d.shape[0]))
                img_2d = opt_3d[focus_z_idx]
        else:
            assert self.simulator is not None
            sample = self.simulator.generate_sample(
                seed=int(rng.integers(0, 2**31 - 1)),
                sample_id=f"otf_{index:06d}",
            )
            img_2d = sample.image_2d
            clean_3d = sample.clean_zstack
            ves_3d = sample.vesicle_mask.astype(np.float32)
            tan_3d = sample.tangent_field
            meta = sample.metadata
            focus_z_idx = int(meta["focus_z_idx"])

        if self.augment:
            img_2d, clean_3d, ves_3d, tan_3d = _apply_3d_spatial_augmentation(
                img_2d, clean_3d, ves_3d, tan_3d, rng
            )

        item: dict[str, Any] = {
            "image_2d": torch.from_numpy(img_2d[None, :, :]).float(),       # (1, H, W)
            "clean_zstack": torch.from_numpy(clean_3d[None, :, :, :]).float(),  # (1, D, H, W)
            "vesicle_mask": torch.from_numpy(ves_3d[None, :, :, :]).float(),    # (1, D, H, W)
            "true_count": torch.tensor(meta["true_count"], dtype=torch.long),
            "total_length_um": torch.tensor(meta["total_length_um"], dtype=torch.float32),
            "focus_z_idx": torch.tensor(focus_z_idx, dtype=torch.long),
            "sample_id": meta["sample_id"],
        }
        if tan_3d is not None:
            item["tangent_field"] = torch.from_numpy(tan_3d).float()        # (3, D, H, W)
        return item
