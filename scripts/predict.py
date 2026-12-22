"""CLI entry point for inference: 5-7 sparse focal slices -> 3D Z-stack (.tif) + count & 3D lengths (.csv)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.nn.functional as F

from vesicle_dna.datasets.zstack_dataset import (
    extract_and_resample_focal_stack,
    resample_focal_stack_along_z,
)
from vesicle_dna.models.unet_2d_to_3d import AsymmetricUNet2Dto3D
from vesicle_dna.postprocess.measurement import VesicleMeasurementResult, extract_and_measure_nanotubes
from vesicle_dna.utils.io import load_training_sample_npz


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def normalize_micrograph_stack(arr: np.ndarray) -> np.ndarray:
    """Percentile-normalize raw microscope image(s) to [0, 1] float32 (matches simulation noise.py)."""
    x = np.asarray(arr, dtype=np.float32)
    # If already normalized in [0, 1] (e.g. from simulated .npz), preserve scale
    if x.min() >= -1e-3 and x.max() <= 1.05 and x.dtype == np.float32:
        return np.clip(x, 0.0, 1.0)
    p_lo, p_hi = np.percentile(x, [1.0, 99.8])
    if p_hi - p_lo < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - p_lo) / (p_hi - p_lo), 0.0, 1.0).astype(np.float32)


def prepare_input_tensor(
    raw_input: np.ndarray,
    in_channels: int,
    num_slices_if_full_zstack: int = 7,
    z_scan_range: tuple[int, int] = (4, 27),
    target_hw: tuple[int, int] = (256, 256),
) -> tuple[torch.Tensor, int]:
    """Convert a 2D image (H, W) or 3D focal stack (K, H, W) into a (1, in_channels, 256, 256) tensor."""
    normed = normalize_micrograph_stack(raw_input)
    if normed.ndim == 2:
        normed = normed[None, :, :]

    k_raw = normed.shape[0]
    if k_raw > in_channels + 4:
        # Input is a full optical Z-stack (e.g. 32 slices) -> sample `num_slices_if_full_zstack` evenly
        aligned, _ = extract_and_resample_focal_stack(
            optical_zstack=normed,
            num_slices=num_slices_if_full_zstack,
            target_channels=in_channels,
            z_range=z_scan_range,
            jitter_slices=0,
        )
        used_k = num_slices_if_full_zstack
    else:
        aligned = resample_focal_stack_along_z(normed, target_channels=in_channels)
        used_k = k_raw

    t = torch.from_numpy(aligned).unsqueeze(0).float()  # (1, C, H, W)
    if (t.shape[2], t.shape[3]) != target_hw:
        t = F.interpolate(t, size=target_hw, mode="bilinear", align_corners=False)
    return t, used_k


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[AsymmetricUNet2Dto3D, list[float], int]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    m_cfg = ckpt.get("model_config", {})
    state = ckpt["model_state_dict"]
    has_mult_weights = any(k.startswith("head_multiplicity.") for k in state.keys())
    in_channels = int(m_cfg.get("in_channels", 7))
    model = AsymmetricUNet2Dto3D(
        in_channels=in_channels,
        depth_slices=int(m_cfg.get("depth_slices", 32)),
        base_channels_2d=int(m_cfg.get("base_channels_2d", 32)),
        base_channels_3d=int(m_cfg.get("base_channels_3d", 16)),
        predict_tangent_field=bool(m_cfg.get("predict_tangent_field", True)),
        predict_vesicle_mask=bool(m_cfg.get("predict_vesicle_mask", True)),
        predict_multiplicity=bool(m_cfg.get("predict_multiplicity", has_mult_weights)),
    ).to(device)
    model.load_state_dict(state)
    model.eval()
    voxel_size_um = [float(v) for v in ckpt.get("voxel_size_um", [1.0, 0.158, 0.158])]
    return model, voxel_size_um, in_channels


def save_prediction_summary_figure(
    input_mip: np.ndarray,
    pred_centerline: np.ndarray,
    result: VesicleMeasurementResult,
    voxel_size_um: list[float],
    used_slices: int,
    sample_name: str,
    out_png: Path,
    gt_meta: dict[str, Any] | None = None,
) -> None:
    dz, dy, dx = voxel_size_um
    d_dim, h_dim, w_dim = pred_centerline.shape

    fig = plt.figure(figsize=(15.0, 3.8), dpi=130)

    ax1 = fig.add_subplot(1, 4, 1)
    ax1.imshow(input_mip, cmap="gray", vmin=0.0, vmax=1.0)
    ax1.set_title(f"Input MIP ({used_slices} focal slices)", fontsize=9.5)
    ax1.axis("off")

    ax2 = fig.add_subplot(1, 4, 2)
    ax2.imshow(pred_centerline.max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
    ax2.set_title("Pred Clean 3D Z-Stack (XY MIP)", fontsize=9.5)
    ax2.axis("off")

    ax3 = fig.add_subplot(1, 4, 3)
    ax3.imshow(
        pred_centerline.max(axis=1),
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        aspect=dz / dx,
        origin="lower",
    )
    ax3.set_title("Pred Clean 3D Z-Stack (XZ MIP)", fontsize=9.5)
    ax3.set_xlabel("X (px)", fontsize=8)
    ax3.set_ylabel("Z slice", fontsize=8)

    ax4 = fig.add_subplot(1, 4, 4, projection="3d")
    cmap = plt.get_cmap("tab20")
    for idx, curve in enumerate(result.spline_curves_um):
        ax4.plot(curve[:, 2], curve[:, 1], curve[:, 0], color=cmap(idx % 20), linewidth=1.8)
    ax4.set_xlim(0, w_dim * dx)
    ax4.set_ylim(0, h_dim * dy)
    ax4.set_zlim(0, d_dim * dz)
    gt_str = (
        f" (GT: N={gt_meta['true_count']}, L={gt_meta['total_length_um']:.1f})"
        if gt_meta is not None and "true_count" in gt_meta
        else ""
    )
    ax4.set_title(
        f"3D Splines: N={result.count}, L={result.total_length_um:.1f} um{gt_str}",
        fontsize=9.0,
    )
    ax4.tick_params(labelsize=6)

    fig.suptitle(sample_name, fontsize=10.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct 32-slice 3D Z-stack and measure DNA nanotubes from 5-7 sparse focal slices."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input .tif/.npz file, directory of samples, or directory of 5-7 2D slice images (with --as-stack).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/unet2d3d_vesicle_dna_best.pt",
        help="Path to trained model checkpoint.",
    )
    parser.add_argument("--out-dir", type=str, default="data/predictions", help="Output directory.")
    parser.add_argument(
        "--num-slices",
        type=int,
        default=7,
        help="Number of slices to sample when input is a full 32-slice .npz/.tif Z-stack (e.g. 5, 6, or 7).",
    )
    parser.add_argument(
        "--as-stack",
        action="store_true",
        help="Treat all 2D images inside --input directory as the 5-7 focal slices of ONE single vesicle.",
    )
    parser.add_argument("--min-length-um", type=float, default=2.8, help="Minimum physical nanotube length (um).")
    parser.add_argument("--high-threshold", type=float, default=0.30, help="Hysteresis high threshold for 3D skeleton.")
    parser.add_argument("--low-threshold", type=float, default=0.14, help="Hysteresis low threshold for 3D skeleton.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, mps, cuda, cpu.")
    args = parser.parse_args()

    device = select_device(args.device)
    model, voxel_size_um, in_channels = load_model_from_checkpoint(args.checkpoint, device)
    dz, dy, dx = voxel_size_um
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    in_path = Path(args.input)
    items: list[tuple[str, np.ndarray, dict[str, Any] | None]] = []

    if in_path.is_dir() and args.as_stack:
        slice_files = sorted(
            [p for p in in_path.iterdir() if p.suffix.lower() in {".tif", ".tiff", ".png"}]
        )
        if not slice_files:
            raise FileNotFoundError(f"No .tif/.tiff/.png slice images found in {in_path}")
        stack = np.stack([tifffile.imread(p) if p.suffix.lower() in {".tif", ".tiff"} else plt.imread(p) for p in slice_files], axis=0)
        items.append((in_path.name, stack, None))
    elif in_path.is_dir():
        files = sorted([p for p in in_path.iterdir() if p.suffix.lower() in {".tif", ".tiff", ".npz"}])
        if not files:
            raise FileNotFoundError(f"No .tif/.tiff/.npz files found in {in_path}")
        for f in files:
            if f.suffix.lower() == ".npz":
                d = load_training_sample_npz(f)
                raw = d["optical_zstack"] if "optical_zstack" in d else d["image_2d"]
                items.append((f.stem, raw, d["metadata"]))
            else:
                items.append((f.stem, tifffile.imread(f), None))
    else:
        if in_path.suffix.lower() == ".npz":
            d = load_training_sample_npz(in_path)
            raw = d["optical_zstack"] if "optical_zstack" in d else d["image_2d"]
            items.append((in_path.stem, raw, d["metadata"]))
        else:
            items.append((in_path.stem, tifffile.imread(in_path), None))

    report_rows: list[dict[str, Any]] = []
    for sample_name, raw_arr, gt_meta in items:
        inp_tensor, used_k = prepare_input_tensor(
            raw_input=raw_arr,
            in_channels=in_channels,
            num_slices_if_full_zstack=args.num_slices,
        )
        with torch.no_grad():
            outputs = model(inp_tensor.to(device))

        pred_cl = outputs["centerline"][0, 0].detach().cpu().numpy()
        pred_tan = (
            outputs["tangent_field"][0].detach().cpu().numpy() if "tangent_field" in outputs else None
        )
        pred_ves = (
            outputs["vesicle_mask"][0, 0].detach().cpu().numpy() if "vesicle_mask" in outputs else None
        )
        pred_mult = (
            outputs["multiplicity"][0, 0].detach().cpu().numpy() if "multiplicity" in outputs else None
        )

        result = extract_and_measure_nanotubes(
            centerline_vol=pred_cl,
            voxel_size_um=voxel_size_um,
            tangent_field=pred_tan,
            vesicle_mask=pred_ves,
            multiplicity_field=pred_mult,
            low_threshold=args.low_threshold,
            high_threshold=args.high_threshold,
            min_length_um=args.min_length_um,
        )

        # 1. Save 16-bit ImageJ/Fiji/Napari 3D Z-stack TIFF
        tif_path = out_dir / f"{sample_name}_pred_zstack.tif"
        tifffile.imwrite(
            tif_path,
            np.round(np.clip(pred_cl, 0.0, 1.0) * 65535.0).astype(np.uint16),
            imagej=True,
            resolution=(1.0 / dx, 1.0 / dy),
            metadata={"axes": "ZYX", "spacing": dz, "unit": "um"},
        )

        # 2. Save 3D fitted curve trajectories & lengths JSON
        json_path = out_dir / f"{sample_name}_curves.json"
        curves_payload = {
            "sample_id": sample_name,
            "num_input_slices": used_k,
            "voxel_size_um": voxel_size_um,
            "pred_count": result.count,
            "total_length_um": result.total_length_um,
            "lengths_um": result.lengths_um,
            "curve_multiplicities": result.curve_multiplicities,
            "curves_zyx_um": [np.round(c, 4).tolist() for c in result.spline_curves_um],
        }
        if gt_meta is not None and "true_count" in gt_meta:
            curves_payload["gt_count"] = gt_meta["true_count"]
            curves_payload["gt_total_length_um"] = gt_meta["total_length_um"]
            curves_payload["gt_lengths_um"] = gt_meta["true_lengths_um"]
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(curves_payload, f, indent=2, ensure_ascii=False)

        # 3. Save 4-panel visual summary PNG
        png_path = out_dir / f"{sample_name}_summary.png"
        save_prediction_summary_figure(
            input_mip=inp_tensor[0].max(dim=0).values.numpy(),
            pred_centerline=pred_cl,
            result=result,
            voxel_size_um=voxel_size_um,
            used_slices=used_k,
            sample_name=sample_name,
            out_png=png_path,
            gt_meta=gt_meta,
        )

        mean_len = round(result.total_length_um / result.count, 4) if result.count > 0 else 0.0
        report_rows.append(
            {
                "sample_id": sample_name,
                "num_input_slices": used_k,
                "pred_count": result.count,
                "total_length_um": result.total_length_um,
                "mean_length_um": mean_len,
                "lengths_um_json": json.dumps(result.lengths_um),
                "pred_zstack_tif": str(tif_path),
            }
        )
        gt_note = (
            f" (GT: N={gt_meta['true_count']}, L_sum={gt_meta['total_length_um']:.2f} um)"
            if gt_meta is not None and "true_count" in gt_meta
            else ""
        )
        print(
            f"[{sample_name}] slices={used_k} -> pred_count={result.count}, "
            f"total_length={result.total_length_um:.2f} um{gt_note} | saved {tif_path}"
        )

    csv_path = out_dir / "predictions_report.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report_rows[0].keys()))
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"\nSaved batch summary report to {csv_path}")


if __name__ == "__main__":
    main()
