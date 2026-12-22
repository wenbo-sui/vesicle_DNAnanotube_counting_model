"""CLI entry point for end-to-end evaluation on test/val set: 3D Dice, Centerline F1, Count MAE, 3D Length Error."""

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
import torch
from tqdm import tqdm

from vesicle_dna.datasets.zstack_dataset import extract_and_resample_focal_stack
from vesicle_dna.models.unet_2d_to_3d import AsymmetricUNet2Dto3D
from vesicle_dna.postprocess.measurement import (
    compute_sample_evaluation_metrics,
    extract_and_measure_nanotubes,
)
from vesicle_dna.utils.io import load_training_sample_npz


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained 2D-to-3D model and 3D postprocessing on test set.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/unet2d3d_vesicle_dna_best.pt",
        help="Path to trained checkpoint.",
    )
    parser.add_argument("--data-dir", type=str, default="data/simulated/test", help="Test .npz directory.")
    parser.add_argument("--out-dir", type=str, default="outputs/evaluation", help="Evaluation output directory.")
    parser.add_argument("--num-slices", type=int, default=7, help="Number of sparse input focal slices (e.g. 5, 6, 7).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit on number of evaluated samples.")
    parser.add_argument("--low-threshold", type=float, default=0.14, help="Hysteresis low threshold.")
    parser.add_argument("--high-threshold", type=float, default=0.30, help="Hysteresis high threshold.")
    parser.add_argument("--min-length-um", type=float, default=2.8, help="Minimum physical nanotube length (um).")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, mps, cuda, cpu.")
    args = parser.parse_args()

    device = select_device(args.device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    m_cfg = ckpt.get("model_config", {})
    state = ckpt["model_state_dict"]
    has_mult_weights = any(k.startswith("head_multiplicity.") for k in state.keys())
    in_channels = int(m_cfg.get("in_channels", 7))
    voxel_size_um = [float(v) for v in ckpt.get("voxel_size_um", [1.0, 0.158, 0.158])]
    dz, dy, dx = voxel_size_um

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

    files = sorted(Path(args.data_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz samples found in {args.data_dir}")
    if args.max_samples is not None:
        files = files[: args.max_samples]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Evaluating {args.checkpoint} (epoch {ckpt.get('epoch', '?')}) on {len(files)} samples "
        f"from {args.data_dir} with K={args.num_slices} input slices on {device}..."
    )

    rows: list[dict[str, Any]] = []
    all_single_tube_errs: list[float] = []
    all_total_len_errs: list[float] = []
    showcase_examples: list[dict[str, Any]] = []

    for idx, fpath in enumerate(tqdm(files, desc=f"Evaluating (K={args.num_slices})")):
        sample = load_training_sample_npz(fpath)
        meta = sample["metadata"]
        gt_cl = sample["clean_zstack"]
        gt_curves = sample["nanotube_curves_um"]
        gt_lengths = meta["true_lengths_um"]

        if in_channels <= 1:
            inp_stack = sample["image_2d"][None, :, :]
        else:
            inp_stack, _ = extract_and_resample_focal_stack(
                optical_zstack=sample["optical_zstack"],
                num_slices=args.num_slices,
                target_channels=in_channels,
                z_range=(4, 27),
                jitter_slices=0,
            )

        inp_t = torch.from_numpy(inp_stack).unsqueeze(0).float().to(device)
        with torch.no_grad():
            outputs = model(inp_t)

        pred_cl = outputs["centerline"][0, 0].detach().cpu().numpy()
        pred_tan = outputs["tangent_field"][0].detach().cpu().numpy() if "tangent_field" in outputs else None
        pred_ves = outputs["vesicle_mask"][0, 0].detach().cpu().numpy() if "vesicle_mask" in outputs else None
        pred_mult = outputs["multiplicity"][0, 0].detach().cpu().numpy() if "multiplicity" in outputs else None

        pred_res = extract_and_measure_nanotubes(
            centerline_vol=pred_cl,
            voxel_size_um=voxel_size_um,
            tangent_field=pred_tan,
            vesicle_mask=pred_ves,
            multiplicity_field=pred_mult,
            low_threshold=args.low_threshold,
            high_threshold=args.high_threshold,
            min_length_um=args.min_length_um,
        )

        m = compute_sample_evaluation_metrics(
            pred_centerline=pred_cl,
            gt_centerline=gt_cl,
            pred_result=pred_res,
            gt_curves_um=gt_curves,
            gt_lengths_um=gt_lengths,
        )

        all_single_tube_errs.extend(m["matched_single_tube_rel_errors"])
        if m["total_length_rel_err"] is not None:
            all_total_len_errs.append(float(m["total_length_rel_err"]))

        single_mean = (
            float(np.mean(m["matched_single_tube_rel_errors"])) if m["matched_single_tube_rel_errors"] else None
        )
        rows.append(
            {
                "sample_id": meta["sample_id"],
                "true_count": m["true_count"],
                "pred_count": m["pred_count"],
                "abs_count_err": m["abs_count_err"],
                "exact_match": m["exact_match"],
                "within_one": m["within_one"],
                "soft_dice": round(m["soft_dice"], 4),
                "centerline_f1": round(m["centerline_f1"], 4),
                "gt_total_length_um": m["gt_total_length_um"],
                "pred_total_length_um": m["pred_total_length_um"],
                "total_length_rel_err": round(m["total_length_rel_err"], 4)
                if m["total_length_rel_err"] is not None
                else "",
                "matched_single_tube_rel_err": round(single_mean, 4) if single_mean is not None else "",
            }
        )

        if len(showcase_examples) < 4 and m["true_count"] >= 2:
            showcase_examples.append(
                {
                    "sample_id": meta["sample_id"],
                    "input_mip": inp_stack.max(axis=0),
                    "gt_cl": gt_cl,
                    "pred_cl": pred_cl,
                    "pred_res": pred_res,
                    "true_count": m["true_count"],
                    "gt_total": m["gt_total_length_um"],
                }
            )

    soft_dices = [float(r["soft_dice"]) for r in rows]
    cl_f1s = [float(r["centerline_f1"]) for r in rows]
    count_errs = [int(r["abs_count_err"]) for r in rows]
    signed_errs = [int(r["pred_count"]) - int(r["true_count"]) for r in rows]

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt.get("epoch", None),
        "data_dir": str(args.data_dir),
        "num_samples": len(rows),
        "num_input_slices": args.num_slices,
        "reconstruction_3d": {
            "mean_soft_dice": round(float(np.mean(soft_dices)), 4),
            "mean_centerline_f1_0p65um": round(float(np.mean(cl_f1s)), 4),
        },
        "counting": {
            "mae": round(float(np.mean(count_errs)), 4),
            "rmse": round(float(np.sqrt(np.mean(np.square(count_errs)))), 4),
            "mean_signed_bias": round(float(np.mean(signed_errs)), 4),
            "exact_match_rate_pct": round(100.0 * float(np.mean([r["exact_match"] for r in rows])), 2),
            "within_pm1_rate_pct": round(100.0 * float(np.mean([r["within_one"] for r in rows])), 2),
        },
        "length_measurement": {
            "matched_single_tube_count": len(all_single_tube_errs),
            "single_tube_mean_rel_error_pct": round(100.0 * float(np.mean(all_single_tube_errs)), 2)
            if all_single_tube_errs
            else None,
            "single_tube_median_rel_error_pct": round(100.0 * float(np.median(all_single_tube_errs)), 2)
            if all_single_tube_errs
            else None,
            "total_length_mean_rel_error_pct": round(100.0 * float(np.mean(all_total_len_errs)), 2)
            if all_total_len_errs
            else None,
            "total_length_median_rel_error_pct": round(100.0 * float(np.median(all_total_len_errs)), 2)
            if all_total_len_errs
            else None,
        },
    }

    tag = f"k{args.num_slices}"
    json_out = out_dir / f"evaluation_summary_{tag}.json"
    csv_out = out_dir / f"per_sample_metrics_{tag}.csv"
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Save 4-row visual showcase figure
    if showcase_examples:
        n_ex = len(showcase_examples)
        fig = plt.figure(figsize=(15.5, 3.3 * n_ex), dpi=130)
        cmap = plt.get_cmap("tab20")
        for r_idx, ex in enumerate(showcase_examples):
            ax1 = fig.add_subplot(n_ex, 5, r_idx * 5 + 1)
            ax1.imshow(ex["input_mip"], cmap="gray", vmin=0.0, vmax=1.0)
            ax1.set_title(f"{ex['sample_id']} Input ({args.num_slices} slices)", fontsize=8.5)
            ax1.axis("off")

            ax2 = fig.add_subplot(n_ex, 5, r_idx * 5 + 2)
            ax2.imshow(ex["gt_cl"].max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
            ax2.set_title(f"GT XY (N={ex['true_count']}, L={ex['gt_total']:.1f} um)", fontsize=8.5)
            ax2.axis("off")

            ax3 = fig.add_subplot(n_ex, 5, r_idx * 5 + 3)
            ax3.imshow(ex["pred_cl"].max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
            ax3.set_title("Pred XY MIP", fontsize=8.5)
            ax3.axis("off")

            ax4 = fig.add_subplot(n_ex, 5, r_idx * 5 + 4)
            ax4.imshow(ex["pred_cl"].max(axis=1), cmap="magma", vmin=0.0, vmax=1.0, aspect=dz / dx, origin="lower")
            ax4.set_title("Pred XZ Side MIP", fontsize=8.5)

            ax5 = fig.add_subplot(n_ex, 5, r_idx * 5 + 5, projection="3d")
            res = ex["pred_res"]
            for ci, c_pts in enumerate(res.spline_curves_um):
                ax5.plot(c_pts[:, 2], c_pts[:, 1], c_pts[:, 0], color=cmap(ci % 20), linewidth=1.6)
            d_dim, h_dim, w_dim = ex["pred_cl"].shape
            ax5.set_xlim(0, w_dim * dx)
            ax5.set_ylim(0, h_dim * dy)
            ax5.set_zlim(0, d_dim * dz)
            ax5.set_title(f"Pred 3D: N={res.count}, L={res.total_length_um:.1f} um", fontsize=8.5)
            ax5.tick_params(labelsize=5.5)

        fig.tight_layout()
        fig.savefig(out_dir / f"test_showcase_{tag}.png")
        plt.close(fig)

    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved detailed results to {json_out} and {csv_out}")


if __name__ == "__main__":
    main()
