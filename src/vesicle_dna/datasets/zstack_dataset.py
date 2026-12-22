"""PyTorch Dataset for offline (.npz) or on-the-fly simulated sparse focal-stack -> 3D Z-stack training pairs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from vesicle_dna.simulation.generator import VesicleNanotubeSimulator
from vesicle_dna.utils.io import load_training_sample_npz


def resample_focal_stack_along_z(stack: np.ndarray, target_channels: int) -> np.ndarray:
    """Linearly resample a (K, H, W) focal stack along the channel/Z axis to (target_channels, H, W)."""
    k = stack.shape[0]
    if k == target_channels:
        return stack.astype(np.float32, copy=False)
    if k == 1:
        return np.repeat(stack.astype(np.float32, copy=False), target_channels, axis=0)

    positions = np.linspace(0.0, float(k - 1), target_channels, dtype=np.float32)
    idx_lo = np.floor(positions).astype(np.int64)
    idx_hi = np.minimum(idx_lo + 1, k - 1)
    alpha = (positions - idx_lo)[:, None, None]
    resampled = (1.0 - alpha) * stack[idx_lo] + alpha * stack[idx_hi]
    return resampled.astype(np.float32, copy=False)


def extract_and_resample_focal_stack(
    optical_zstack: np.ndarray,
    num_slices: int,
    target_channels: int = 7,
    z_range: tuple[int, int] = (4, 27),
    jitter_slices: int = 0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Sample `num_slices` evenly spaced focal planes from `optical_zstack` and align to `target_channels`."""
    d_dim = optical_zstack.shape[0]
    lo = int(np.clip(z_range[0], 0, d_dim - 1))
    hi = int(np.clip(z_range[1], lo, d_dim - 1))

    if jitter_slices > 0 and rng is not None:
        shift = int(rng.integers(-jitter_slices, jitter_slices + 1))
        lo = int(np.clip(lo + shift, 0, d_dim - 1))
        hi = int(np.clip(hi + shift, lo, d_dim - 1))

    if num_slices <= 1:
        raw_idxs = np.array([(lo + hi) // 2], dtype=np.int64)
    else:
        raw_idxs = np.round(np.linspace(lo, hi, num_slices)).astype(np.int64)
        raw_idxs = np.clip(raw_idxs, 0, d_dim - 1)

    stack = optical_zstack[raw_idxs].astype(np.float32, copy=False)
    aligned = resample_focal_stack_along_z(stack, target_channels)
    return aligned, raw_idxs.tolist()


def _apply_3d_spatial_augmentation(
    input_stack: np.ndarray,
    clean_zstack: np.ndarray,
    multiplicity_field: np.ndarray,
    vesicle_mask: np.ndarray,
    tangent_field: np.ndarray | None,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Apply synchronized random flips and 90-deg XY rotations to (C, H, W) input and 3D targets."""
    img = input_stack
    cln = clean_zstack
    mult = multiplicity_field
    ves = vesicle_mask
    tan = tangent_field.copy() if tangent_field is not None else None

    # Random flip along Y (axis -2)
    if rng.uniform() < 0.5:
        img = np.flip(img, axis=1)
        cln = np.flip(cln, axis=1)
        mult = np.flip(mult, axis=1)
        ves = np.flip(ves, axis=1)
        if tan is not None:
            tan = np.flip(tan, axis=2)
            tan[1] = -tan[1]  # Negate ty component

    # Random flip along X (axis -1)
    if rng.uniform() < 0.5:
        img = np.flip(img, axis=2)
        cln = np.flip(cln, axis=2)
        mult = np.flip(mult, axis=2)
        ves = np.flip(ves, axis=2)
        if tan is not None:
            tan = np.flip(tan, axis=3)
            tan[2] = -tan[2]  # Negate tx component

    # Random 90-degree rotation k in {0, 1, 2, 3} in the (Y, X) plane
    k = int(rng.integers(0, 4))
    if k > 0:
        img = np.rot90(img, k=k, axes=(1, 2))
        cln = np.rot90(cln, k=k, axes=(1, 2))
        mult = np.rot90(mult, k=k, axes=(1, 2))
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
        np.ascontiguousarray(mult),
        np.ascontiguousarray(ves),
        np.ascontiguousarray(tan) if tan is not None else None,
    )


class VesicleZStackDataset(Dataset):
    """PyTorch Dataset returning paired sparse focal-stack input (C, H, W) and 3D Z-stack targets.

    Supports both:
      1. On-the-fly simulation (`simulator=VesicleNanotubeSimulator(...)`, `virtual_length=4000`)
      2. Offline pre-generated `.npz` directory (`data_dir="data/simulated/val"`, containing `optical_zstack`)

    When `target_input_channels > 1` (e.g. 7), samples `k` focal slices from `slice_count_choices`
    (e.g. [5, 6, 7]) and linearly resamples along Z to `target_input_channels` so a single model
    natively handles 5–7 real microscope slices at inference time.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        simulator: VesicleNanotubeSimulator | None = None,
        virtual_length: int = 1000,
        augment: bool = False,
        target_input_channels: int = 7,
        slice_count_choices: Sequence[int] = (5, 6, 7),
        slice_count_probs: Sequence[float] | None = (0.25, 0.25, 0.50),
        z_scan_range: tuple[int, int] = (4, 27),
        slice_jitter: int = 1,
        base_seed: int = 42,
    ) -> None:
        if data_dir is None and simulator is None:
            raise ValueError("Provide either `data_dir` (offline .npz folder) or `simulator` (on-the-fly).")

        self.simulator = simulator
        self.augment = augment
        self.target_input_channels = int(target_input_channels)
        self.slice_count_choices = tuple(int(v) for v in slice_count_choices)
        if slice_count_probs is not None:
            probs = np.asarray(slice_count_probs, dtype=np.float64)
            probs = probs / probs.sum()
            self.slice_count_probs: np.ndarray | None = probs
        else:
            self.slice_count_probs = None
        self.z_scan_range = (int(z_scan_range[0]), int(z_scan_range[1]))
        self.slice_jitter = int(slice_jitter)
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
        rng = np.random.default_rng(self.base_seed + index * 10007 + np.random.randint(0, 1_000_000))

        if self.files:
            loaded = load_training_sample_npz(self.files[index])
            img_2d = loaded["image_2d"]
            opt_3d = loaded.get("optical_zstack")
            clean_3d = loaded["clean_zstack"]
            mult_3d = loaded.get("multiplicity_field")
            if mult_3d is None:
                mult_3d = np.ones_like(clean_3d, dtype=np.float32)
            ves_3d = loaded["vesicle_mask"]
            tan_3d = loaded.get("tangent_field")
            meta = loaded["metadata"]
            focus_z_idx = int(meta["focus_z_idx"])
        else:
            assert self.simulator is not None
            sample = self.simulator.generate_sample(
                seed=int(rng.integers(0, 2**31 - 1)),
                sample_id=f"otf_{index:06d}",
            )
            img_2d = sample.image_2d
            opt_3d = sample.optical_zstack
            clean_3d = sample.clean_zstack
            mult_3d = sample.multiplicity_field
            ves_3d = sample.vesicle_mask.astype(np.float32)
            tan_3d = sample.tangent_field
            meta = sample.metadata
            focus_z_idx = int(meta["focus_z_idx"])

        if self.target_input_channels <= 1:
            input_stack = img_2d[None, :, :].astype(np.float32, copy=False)
            num_slices = 1
        else:
            if opt_3d is None:
                raise KeyError(
                    "Multi-slice training/validation requires `optical_zstack` in the sample. "
                    "Generate offline val/test without `--no-optical-zstack` or use on-the-fly simulation."
                )
            if len(self.slice_count_choices) == 1:
                num_slices = self.slice_count_choices[0]
            else:
                num_slices = int(rng.choice(self.slice_count_choices, p=self.slice_count_probs))
            input_stack, _ = extract_and_resample_focal_stack(
                optical_zstack=opt_3d,
                num_slices=num_slices,
                target_channels=self.target_input_channels,
                z_range=self.z_scan_range,
                jitter_slices=self.slice_jitter,
                rng=rng,
            )

        if self.augment:
            input_stack, clean_3d, mult_3d, ves_3d, tan_3d = _apply_3d_spatial_augmentation(
                input_stack, clean_3d, mult_3d, ves_3d, tan_3d, rng
            )

        item: dict[str, Any] = {
            "image_2d": torch.from_numpy(input_stack).float(),                  # (C, H, W)
            "clean_zstack": torch.from_numpy(clean_3d[None, :, :, :]).float(),  # (1, D, H, W)
            "multiplicity_field": torch.from_numpy(mult_3d[None, :, :, :]).float(),  # (1, D, H, W)
            "vesicle_mask": torch.from_numpy(ves_3d[None, :, :, :]).float(),    # (1, D, H, W)
            "true_count": torch.tensor(meta["true_count"], dtype=torch.long),
            "total_length_um": torch.tensor(meta["total_length_um"], dtype=torch.float32),
            "focus_z_idx": torch.tensor(focus_z_idx, dtype=torch.long),
            "num_input_slices": torch.tensor(num_slices, dtype=torch.long),
            "sample_id": meta["sample_id"],
        }
        if tan_3d is not None:
            item["tangent_field"] = torch.from_numpy(tan_3d).float()            # (3, D, H, W)
        return item
