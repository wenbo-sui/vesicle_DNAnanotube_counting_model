"""CLI entry point for training the 2D-to-3D Z-stack reconstruction model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from vesicle_dna.datasets.zstack_dataset import VesicleZStackDataset
from vesicle_dna.models.losses import Vesicle3DReconstructionLoss
from vesicle_dna.models.unet_2d_to_3d import AsymmetricUNet2Dto3D
from vesicle_dna.simulation.generator import VesicleNanotubeSimulator
from vesicle_dna.utils.io import load_yaml_config


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def save_val_preview(
    model: AsymmetricUNet2Dto3D,
    val_loader: DataLoader,
    device: torch.device,
    out_path: Path,
    voxel_size_um: list[float],
) -> None:
    model.eval()
    batch = next(iter(val_loader))
    img_2d = batch["image_2d"][:1].to(device)
    outputs = model(img_2d)

    in_img = batch["image_2d"][0].max(dim=0).values.numpy()
    n_in_slices = int(batch.get("num_input_slices", torch.tensor([batch["image_2d"].shape[1]]))[0])
    gt_cl = batch["clean_zstack"][0, 0].numpy()
    pred_cl = outputs["centerline"][0, 0].detach().cpu().numpy()
    dz, _, dx = voxel_size_um

    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2), dpi=120)
    axes[0].imshow(in_img, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0].set_title(f"Input MIP ({n_in_slices} slices, N={int(batch['true_count'][0])})", fontsize=9)
    axes[0].axis("off")

    axes[1].imshow(gt_cl.max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
    axes[1].set_title("GT Clean XY MIP", fontsize=9)
    axes[1].axis("off")

    axes[2].imshow(pred_cl.max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
    axes[2].set_title("Pred Clean XY MIP", fontsize=9)
    axes[2].axis("off")

    axes[3].imshow(gt_cl.max(axis=1), cmap="magma", vmin=0.0, vmax=1.0, aspect=dz / dx, origin="lower")
    axes[3].set_title("GT Clean XZ MIP", fontsize=9)

    axes[4].imshow(pred_cl.max(axis=1), cmap="magma", vmin=0.0, vmax=1.0, aspect=dz / dx, origin="lower")
    axes[4].set_title("Pred Clean XZ MIP", fontsize=9)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_epoch(
    model: AsymmetricUNet2Dto3D,
    loader: DataLoader,
    criterion: Vesicle3DReconstructionLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float = 1.0,
    grad_accum_steps: int = 1,
    desc: str = "Train",
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    sums: dict[str, float] = {}
    n_batches = 0
    accum = max(1, int(grad_accum_steps))

    if is_train:
        optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(loader, desc=desc, leave=False)
    for step_idx, batch in enumerate(pbar, start=1):
        img_2d = batch["image_2d"].to(device, non_blocking=True)
        targets = {
            "clean_zstack": batch["clean_zstack"].to(device, non_blocking=True),
            "vesicle_mask": batch["vesicle_mask"].to(device, non_blocking=True),
        }
        if "tangent_field" in batch:
            targets["tangent_field"] = batch["tangent_field"].to(device, non_blocking=True)
        if "multiplicity_field" in batch:
            targets["multiplicity_field"] = batch["multiplicity_field"].to(device, non_blocking=True)

        if is_train:
            outputs = model(img_2d)
            loss, metrics = criterion(outputs, targets)
            (loss / accum).backward()
            if step_idx % accum == 0 or step_idx == len(loader):
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if device.type == "mps" and step_idx % 200 == 0:
                torch.mps.empty_cache()
        else:
            with torch.no_grad():
                outputs = model(img_2d)
                _, metrics = criterion(outputs, targets)

        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        n_batches += 1
        pbar.set_postfix(
            loss=f"{metrics['loss_total']:.4f}",
            dice=f"{metrics['soft_dice']:.4f}",
        )

    return {k: v / max(n_batches, 1) for k, v in sums.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 2D-to-3D vesicle DNA nanotube reconstruction model.")
    parser.add_argument("--sim-config", type=str, default="configs/simulation.yaml", help="Simulation config path.")
    parser.add_argument("--train-config", type=str, default="configs/train.yaml", help="Training config path.")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, mps, cuda, cpu.")
    parser.add_argument("--epochs", type=int, default=None, help="Override total training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume optimizer/epoch from.")
    parser.add_argument("--pretrained", type=str, default=None, help="Warm-start model weights (strict=False fine-tuning).")
    parser.add_argument("--patience", type=int, default=None, help="Override early stopping patience (0 to disable).")
    args = parser.parse_args()

    sim_cfg = load_yaml_config(args.sim_config)
    train_cfg = load_yaml_config(args.train_config)

    exp_cfg = train_cfg["experiment"]
    data_cfg = train_cfg["data"]
    model_cfg = train_cfg["model"]
    loss_cfg = train_cfg["loss"]
    opt_cfg = train_cfg["optimizer"]
    es_cfg = train_cfg.get("early_stopping", {})

    es_enabled = bool(es_cfg.get("enabled", True))
    es_patience = int(args.patience if args.patience is not None else es_cfg.get("patience", 8))
    if es_patience <= 0:
        es_enabled = False
    es_min_delta = float(es_cfg.get("min_delta", 1e-4))

    seed = int(exp_cfg.get("seed", 42))
    set_seed(seed)

    device = select_device(args.device)
    epochs = int(args.epochs if args.epochs is not None else opt_cfg["epochs"])
    batch_size = int(args.batch_size if args.batch_size is not None else data_cfg["batch_size"])
    grad_accum_steps = int(data_cfg.get("grad_accum_steps", 1))
    num_workers = int(data_cfg.get("num_workers", 4))

    out_dir = Path(exp_cfg.get("output_dir", "checkpoints")) / exp_cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    final_model_dir = Path(exp_cfg.get("final_model_dir", "models"))
    final_model_dir.mkdir(parents=True, exist_ok=True)

    # Build datasets
    on_the_fly = bool(data_cfg.get("on_the_fly_simulation", True))
    data_root = Path(data_cfg.get("data_dir", "data/simulated"))
    in_channels = int(model_cfg.get("in_channels", data_cfg.get("input_slices_channels", 7)))
    train_slice_counts = tuple(data_cfg.get("train_slice_counts", [5, 6, 7]))
    train_slice_probs = data_cfg.get("train_slice_probs", [0.25, 0.25, 0.50])
    val_slice_count = int(data_cfg.get("val_slice_count", in_channels))
    z_scan_range = tuple(data_cfg.get("z_scan_range", [4, 27]))
    slice_jitter = int(data_cfg.get("slice_jitter", 1))

    if on_the_fly:
        simulator = VesicleNanotubeSimulator(sim_cfg)
        train_ds = VesicleZStackDataset(
            simulator=simulator,
            virtual_length=int(data_cfg.get("train_samples", 4000)),
            augment=True,
            target_input_channels=in_channels,
            slice_count_choices=train_slice_counts,
            slice_count_probs=train_slice_probs,
            z_scan_range=z_scan_range,
            slice_jitter=slice_jitter,
            base_seed=seed,
        )
        val_dir = data_root / "val"
        if val_dir.exists() and any(val_dir.glob("*.npz")):
            val_ds = VesicleZStackDataset(
                data_dir=val_dir,
                augment=False,
                target_input_channels=in_channels,
                slice_count_choices=(val_slice_count,),
                slice_count_probs=None,
                z_scan_range=z_scan_range,
                slice_jitter=0,
                base_seed=seed + 1000,
            )
        else:
            val_ds = VesicleZStackDataset(
                simulator=simulator,
                virtual_length=int(data_cfg.get("val_samples", 500)),
                augment=False,
                target_input_channels=in_channels,
                slice_count_choices=(val_slice_count,),
                slice_count_probs=None,
                z_scan_range=z_scan_range,
                slice_jitter=0,
                base_seed=seed + 1000,
            )
    else:
        train_ds = VesicleZStackDataset(
            data_dir=data_root / "train",
            augment=True,
            target_input_channels=in_channels,
            slice_count_choices=train_slice_counts,
            slice_count_probs=train_slice_probs,
            z_scan_range=z_scan_range,
            slice_jitter=slice_jitter,
            base_seed=seed,
        )
        val_ds = VesicleZStackDataset(
            data_dir=data_root / "val",
            augment=False,
            target_input_channels=in_channels,
            slice_count_choices=(val_slice_count,),
            slice_count_probs=None,
            z_scan_range=z_scan_range,
            slice_jitter=0,
            base_seed=seed + 1000,
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    # Model
    depth_slices = int(model_cfg.get("depth_slices", sim_cfg["volume"]["grid_size"][0]))
    model = AsymmetricUNet2Dto3D(
        in_channels=int(model_cfg.get("in_channels", 1)),
        depth_slices=depth_slices,
        base_channels_2d=int(model_cfg.get("base_channels_2d", 32)),
        base_channels_3d=int(model_cfg.get("base_channels_3d", 16)),
        predict_tangent_field=bool(model_cfg.get("predict_tangent_field", True)),
        predict_vesicle_mask=bool(model_cfg.get("predict_vesicle_mask", True)),
        predict_multiplicity=bool(model_cfg.get("predict_multiplicity", True)),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device: {device} | Model params: {n_params / 1e6:.2f}M")
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)} | Batch size: {batch_size} | Epochs: {epochs}")
    es_desc = f"enabled (patience={es_patience}, min_delta={es_min_delta})" if es_enabled else "disabled"
    print(f"Early stopping: {es_desc} | Checkpoints dir: {out_dir}")

    criterion = Vesicle3DReconstructionLoss(
        centerline_weight=float(loss_cfg.get("centerline_weight", 1.0)),
        dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
        tangent_cosine_weight=float(loss_cfg.get("tangent_cosine_weight", 0.5)),
        vesicle_mask_weight=float(loss_cfg.get("vesicle_mask_weight", 0.2)),
        multiplicity_weight=float(loss_cfg.get("multiplicity_weight", 0.4)),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(opt_cfg.get("lr", 3e-4)),
        weight_decay=float(opt_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    pretrained_path = args.pretrained or exp_cfg.get("pretrained_checkpoint")
    if pretrained_path and not args.resume and Path(pretrained_path).exists():
        pre_ckpt = torch.load(pretrained_path, map_location=device)
        state = pre_ckpt.get("model_state_dict", pre_ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"Warm-started from {pretrained_path} (prev epoch={pre_ckpt.get('epoch', '?')}) | "
            f"new_params={missing}, unexpected={unexpected}",
            flush=True,
        )

    start_epoch = 1
    best_val_loss = float("inf")
    epochs_no_improve = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        epochs_no_improve = int(ckpt.get("epochs_no_improve", 0))
        print(
            f"Resumed from {args.resume} at epoch {start_epoch} "
            f"(best_val_loss={best_val_loss:.4f}, no_improve={epochs_no_improve})"
        )

    # Save resolved config snapshot
    with open(out_dir / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump({"train": train_cfg, "simulation": sim_cfg, "device": str(device), "params": n_params}, f, indent=2)

    history_path = out_dir / "history.csv"
    write_header = not history_path.exists() or start_epoch == 1
    fieldnames = [
        "epoch",
        "lr",
        "epoch_sec",
        "train_loss",
        "train_dice",
        "train_center",
        "train_tan",
        "train_ves",
        "train_mult_mae",
        "val_loss",
        "val_dice",
        "val_center",
        "val_tan",
        "val_ves",
        "val_mult_mae",
    ]
    if write_header:
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        lr_now = optimizer.param_groups[0]["lr"]

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            grad_clip=1.0,
            grad_accum_steps=grad_accum_steps,
            desc=f"Epoch {epoch}/{epochs} [Train]",
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, device, optimizer=None, desc=f"Epoch {epoch}/{epochs} [Val]"
        )
        scheduler.step()
        if device.type == "mps":
            torch.mps.empty_cache()
        elapsed = time.time() - t0

        val_loss = val_metrics["loss_total"]
        is_best = val_loss < best_val_loss
        if val_loss < best_val_loss - es_min_delta:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        if is_best:
            best_val_loss = val_loss

        ckpt_payload: dict[str, Any] = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "epochs_no_improve": epochs_no_improve,
            "val_metrics": val_metrics,
            "model_config": model_cfg,
            "voxel_size_um": sim_cfg["volume"]["voxel_size_um"],
        }
        torch.save(ckpt_payload, out_dir / "last.pt")
        if is_best:
            torch.save(ckpt_payload, out_dir / "best.pt")

        if epoch == 1 or epoch % 5 == 0 or is_best:
            save_val_preview(
                model,
                val_loader,
                device,
                out_dir / "val_previews" / f"epoch_{epoch:03d}.png",
                sim_cfg["volume"]["voxel_size_um"],
            )

        row = {
            "epoch": epoch,
            "lr": f"{lr_now:.6e}",
            "epoch_sec": f"{elapsed:.1f}",
            "train_loss": f"{train_metrics['loss_total']:.5f}",
            "train_dice": f"{train_metrics['soft_dice']:.5f}",
            "train_center": f"{train_metrics.get('loss_center', 0.0):.5f}",
            "train_tan": f"{train_metrics.get('loss_tan', 0.0):.5f}",
            "train_ves": f"{train_metrics.get('loss_ves', 0.0):.5f}",
            "train_mult_mae": f"{train_metrics.get('mult_mae', 0.0):.5f}",
            "val_loss": f"{val_metrics['loss_total']:.5f}",
            "val_dice": f"{val_metrics['soft_dice']:.5f}",
            "val_center": f"{val_metrics.get('loss_center', 0.0):.5f}",
            "val_tan": f"{val_metrics.get('loss_tan', 0.0):.5f}",
            "val_ves": f"{val_metrics.get('loss_ves', 0.0):.5f}",
            "val_mult_mae": f"{val_metrics.get('mult_mae', 0.0):.5f}",
        }
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow(row)

        star = " *BEST*" if is_best else (f" (no_imp={epochs_no_improve}/{es_patience})" if es_enabled else "")
        mult_str = f", mult_mae={val_metrics['mult_mae']:.3f}" if "mult_mae" in val_metrics else ""
        print(
            f"[Epoch {epoch:03d}/{epochs:03d}] {elapsed:5.1f}s | lr={lr_now:.2e} | "
            f"train_loss={train_metrics['loss_total']:.4f} (dice={train_metrics['soft_dice']:.4f}) | "
            f"val_loss={val_metrics['loss_total']:.4f} (dice={val_metrics['soft_dice']:.4f}{mult_str}){star}",
            flush=True,
        )

        if es_enabled and epochs_no_improve >= es_patience:
            print(
                f"\nEarly stopping triggered at epoch {epoch}: val_loss did not improve by "
                f">= {es_min_delta} for {es_patience} consecutive epochs.",
                flush=True,
            )
            break

    best_ckpt = out_dir / "best.pt"
    if best_ckpt.exists():
        final_model_path = final_model_dir / f"{exp_cfg['name']}_best.pt"
        shutil.copy2(best_ckpt, final_model_path)
        print(f"\nTraining complete! Best val_loss={best_val_loss:.4f}")
        print(f"  Intermediate checkpoints: {out_dir}")
        print(f"  Final exported model:     {final_model_path}")
    else:
        print(f"\nTraining complete! Best val_loss={best_val_loss:.4f} saved at {best_ckpt}")


if __name__ == "__main__":
    main()
