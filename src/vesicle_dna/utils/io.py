"""I/O helpers for saving/loading simulated Z-stack training samples (.npz, ImageJ/OME-TIFF, JSON/CSV)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import yaml

from vesicle_dna.simulation.generator import SimulatedTrainingSample


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_training_sample_npz(
    sample: SimulatedTrainingSample,
    out_dir: str | Path,
    save_optical_zstack: bool = True,
    save_tangent_field: bool = True,
    save_instance_mask: bool = True,
) -> Path:
    """Save a simulated training sample as a compressed .npz archive + curve coordinates."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / f"{sample.sample_id}.npz"

    # Concatenate variable-length 3D polyline curves with an index offset array for compact storage
    if sample.nanotube_curves_um:
        curves_concat = np.concatenate(sample.nanotube_curves_um, axis=0).astype(np.float32)
        curve_offsets = np.cumsum([0] + [len(c) for c in sample.nanotube_curves_um], dtype=np.int32)
    else:
        curves_concat = np.zeros((0, 3), dtype=np.float32)
        curve_offsets = np.array([0], dtype=np.int32)

    payload: dict[str, Any] = {
        "image_2d": sample.image_2d.astype(np.float32),
        "clean_zstack": sample.clean_zstack.astype(np.float16),
        "multiplicity_field": sample.multiplicity_field.astype(np.float16),
        "vesicle_mask": sample.vesicle_mask.astype(np.uint8),
        "curves_zyx_um": curves_concat,
        "curve_offsets": curve_offsets,
        "metadata_json": np.array(json.dumps(sample.metadata, ensure_ascii=False)),
    }
    if save_optical_zstack:
        payload["optical_zstack"] = sample.optical_zstack.astype(np.float16)
    if save_tangent_field:
        payload["tangent_field"] = sample.tangent_field.astype(np.float16)
    if save_instance_mask:
        payload["instance_mask"] = sample.instance_mask.astype(np.uint16)

    np.savez_compressed(file_path, **payload)
    return file_path


def load_training_sample_npz(npz_path: str | Path) -> dict[str, Any]:
    """Load a compressed .npz sample back into float32 numpy arrays and parsed metadata dict."""
    with np.load(npz_path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata_json"].item()))
        curves_concat = archive["curves_zyx_um"].astype(np.float32)
        offsets = archive["curve_offsets"].astype(np.int32)
        curves = [curves_concat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]

        result: dict[str, Any] = {
            "image_2d": archive["image_2d"].astype(np.float32),
            "clean_zstack": archive["clean_zstack"].astype(np.float32),
            "vesicle_mask": archive["vesicle_mask"].astype(np.float32),
            "nanotube_curves_um": curves,
            "metadata": meta,
        }
        if "multiplicity_field" in archive:
            result["multiplicity_field"] = archive["multiplicity_field"].astype(np.float32)
        if "optical_zstack" in archive:
            result["optical_zstack"] = archive["optical_zstack"].astype(np.float32)
        if "tangent_field" in archive:
            result["tangent_field"] = archive["tangent_field"].astype(np.float32)
        if "instance_mask" in archive:
            result["instance_mask"] = archive["instance_mask"].astype(np.int64)
        return result


def export_sample_tiffs(sample: SimulatedTrainingSample, out_dir: str | Path) -> dict[str, Path]:
    """Export Fiji/ImageJ-compatible 16-bit 2D micrograph, optical Z-stack, and clean 3D Z-stack TIFFs."""
    tiff_dir = Path(out_dir)
    tiff_dir.mkdir(parents=True, exist_ok=True)
    dz, dy, dx = sample.metadata["voxel_size_um"]

    res_xy = (1.0 / dx, 1.0 / dy)
    ij_meta_3d = {"axes": "ZYX", "spacing": dz, "unit": "um"}
    ij_meta_2d = {"axes": "YX", "unit": "um"}

    p_img2d = tiff_dir / f"{sample.sample_id}_input2d.tif"
    p_opt3d = tiff_dir / f"{sample.sample_id}_optical_zstack.tif"
    p_cln3d = tiff_dir / f"{sample.sample_id}_clean_zstack.tif"

    tifffile.imwrite(
        p_img2d,
        sample.image_2d_uint16,
        imagej=True,
        resolution=res_xy,
        metadata=ij_meta_2d,
    )
    tifffile.imwrite(
        p_opt3d,
        np.round(sample.optical_zstack * 65535.0).astype(np.uint16),
        imagej=True,
        resolution=res_xy,
        metadata=ij_meta_3d,
    )
    tifffile.imwrite(
        p_cln3d,
        np.round(sample.clean_zstack * 65535.0).astype(np.uint16),
        imagej=True,
        resolution=res_xy,
        metadata=ij_meta_3d,
    )
    return {"input_2d": p_img2d, "optical_zstack": p_opt3d, "clean_zstack": p_cln3d}


def write_manifest_csv(metadata_list: list[dict[str, Any]], csv_path: str | Path) -> None:
    """Write a summary manifest CSV with ground-truth nanotube counts and 3D lengths for all samples."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "split",
        "true_count",
        "total_length_um",
        "mean_length_um",
        "focus_z_idx",
        "focus_z_um",
        "vesicle_radius_xy_um",
        "vesicle_radius_z_um",
        "peak_photons",
        "true_lengths_json",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for m in metadata_list:
            lengths = m["true_lengths_um"]
            mean_len = round(sum(lengths) / len(lengths), 4) if lengths else 0.0
            radii = m["vesicle_radii_um"]
            writer.writerow(
                {
                    "sample_id": m["sample_id"],
                    "split": m.get("split", "train"),
                    "true_count": m["true_count"],
                    "total_length_um": m["total_length_um"],
                    "mean_length_um": mean_len,
                    "focus_z_idx": m["focus_z_idx"],
                    "focus_z_um": m["focus_z_um"],
                    "vesicle_radius_xy_um": round(0.5 * (radii[1] + radii[2]), 4),
                    "vesicle_radius_z_um": radii[0],
                    "peak_photons": m["peak_photons"],
                    "true_lengths_json": json.dumps(lengths),
                }
            )
