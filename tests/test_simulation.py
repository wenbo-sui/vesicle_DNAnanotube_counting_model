"""Unit tests for 3D Vesicle + DNA Nanotube simulation engine, .npz I/O, and PyTorch Dataset."""

from pathlib import Path
import numpy as np
import torch

from vesicle_dna.datasets.zstack_dataset import VesicleZStackDataset
from vesicle_dna.simulation.generator import VesicleNanotubeSimulator
from vesicle_dna.utils.io import load_training_sample_npz, load_yaml_config, save_training_sample_npz


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "simulation.yaml"


def test_wlc_confinement_and_volumes() -> None:
    cfg = load_yaml_config(CONFIG_PATH)
    sim = VesicleNanotubeSimulator(cfg)
    sample = sim.generate_sample(seed=123, sample_id="test_001", override_count=6)

    d_dim, h_dim, w_dim = cfg["volume"]["grid_size"]
    assert sample.image_2d.shape == (h_dim, w_dim)
    assert sample.image_2d_uint16.dtype == np.uint16
    assert sample.optical_zstack.shape == (d_dim, h_dim, w_dim)
    assert sample.clean_zstack.shape == (d_dim, h_dim, w_dim)
    assert sample.tangent_field.shape == (3, d_dim, h_dim, w_dim)
    assert sample.instance_mask.shape == (d_dim, h_dim, w_dim)
    assert sample.metadata["true_count"] == 6
    assert len(sample.metadata["true_lengths_um"]) == 6

    # Verify all curve points remain strictly confined inside the 3D ellipsoidal vesicle
    center = np.array(sample.metadata["vesicle_center_um"])
    radii = np.array(sample.metadata["vesicle_radii_um"])
    for curve in sample.nanotube_curves_um:
        rel_norm = np.linalg.norm((curve - center) / radii, axis=1)
        assert np.all(rel_norm <= 1.001), f"Nanotube escaped vesicle: max rel_norm={rel_norm.max()}"

    # Verify foreground tangent vectors have unit norm
    core_mask = sample.clean_zstack >= 0.25
    assert np.any(core_mask)
    tan_norms = np.linalg.norm(sample.tangent_field[:, core_mask], axis=0)
    assert np.allclose(tan_norms, 1.0, atol=1e-3)


def test_empty_vesicle_sample() -> None:
    cfg = load_yaml_config(CONFIG_PATH)
    sim = VesicleNanotubeSimulator(cfg)
    sample = sim.generate_sample(seed=999, sample_id="empty_000", override_count=0)

    assert sample.metadata["true_count"] == 0
    assert sample.metadata["total_length_um"] == 0.0
    assert float(sample.clean_zstack.max()) == 0.0
    assert int(sample.instance_mask.max()) == 0
    assert np.isfinite(sample.image_2d).all()


def test_npz_roundtrip_and_pytorch_dataset(tmp_path: Path) -> None:
    cfg = load_yaml_config(CONFIG_PATH)
    sim = VesicleNanotubeSimulator(cfg)
    for i in range(2):
        s = sim.generate_sample(seed=42 + i, sample_id=f"train_{i:05d}", override_count=3 + i)
        save_training_sample_npz(s, tmp_path)

    loaded = load_training_sample_npz(tmp_path / "train_00000.npz")
    assert loaded["metadata"]["true_count"] == 3
    assert len(loaded["nanotube_curves_um"]) == 3

    ds = VesicleZStackDataset(data_dir=tmp_path, augment=True, random_focal_slice_prob=0.5)
    assert len(ds) == 2
    batch_item = ds[0]

    d_dim, h_dim, w_dim = cfg["volume"]["grid_size"]
    assert batch_item["image_2d"].shape == (1, h_dim, w_dim)
    assert batch_item["clean_zstack"].shape == (1, d_dim, h_dim, w_dim)
    assert batch_item["tangent_field"].shape == (3, d_dim, h_dim, w_dim)
    assert batch_item["image_2d"].dtype == torch.float32

    # Ensure augmented tangent vectors remain unit length on foreground voxels
    fg = batch_item["clean_zstack"][0] >= 0.25
    norms = torch.linalg.vector_norm(batch_item["tangent_field"][:, fg], dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-2)
