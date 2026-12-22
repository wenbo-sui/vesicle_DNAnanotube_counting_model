"""Multi-task 3D reconstruction loss functions for vesicle DNA nanotube Z-stack recovery.

All masked foreground losses use fixed-shape tensor multiplication and division (avoiding dynamic
boolean indexing `tensor[mask]` and GPU->CPU `.sum() > 0` syncs) so Apple Silicon MPS reuses
static Metal buffers without unified-memory cache growth.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Continuous 3D Soft-Dice loss over (D, H, W) averaged across the batch."""
    dims = (1, 2, 3, 4)
    inter = (pred * target).sum(dim=dims)
    denom = pred.pow(2).sum(dim=dims) + target.pow(2).sum(dim=dims)
    dice = (2.0 * inter + eps) / (denom + eps)
    return 1.0 - dice.mean()


class Vesicle3DReconstructionLoss(nn.Module):
    """Composite loss: foreground-weighted centerline regression + 3D Soft-Dice +
    undirected tangent cosine loss + 3D vesicle mask BCE/Dice + bundle multiplicity Smooth-L1.
    """

    def __init__(
        self,
        centerline_weight: float = 1.0,
        dice_weight: float = 1.0,
        tangent_cosine_weight: float = 0.5,
        vesicle_mask_weight: float = 0.2,
        multiplicity_weight: float = 0.4,
        fg_alpha: float = 20.0,
        tangent_fg_threshold: float = 0.3,
        multiplicity_fg_threshold: float = 0.25,
    ) -> None:
        super().__init__()
        self.centerline_weight = float(centerline_weight)
        self.dice_weight = float(dice_weight)
        self.tangent_cosine_weight = float(tangent_cosine_weight)
        self.vesicle_mask_weight = float(vesicle_mask_weight)
        self.multiplicity_weight = float(multiplicity_weight)
        self.fg_alpha = float(fg_alpha)
        self.tangent_fg_threshold = float(tangent_fg_threshold)
        self.multiplicity_fg_threshold = float(multiplicity_fg_threshold)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        pred_cl = outputs["centerline"]
        target_cl = batch["clean_zstack"]

        # 1. Foreground-weighted Smooth-L1 regression for sparse 3D centerlines
        weight_map = 1.0 + self.fg_alpha * target_cl
        loss_center = (weight_map * F.smooth_l1_loss(pred_cl, target_cl, beta=0.1, reduction="none")).mean()

        # 2. 3D Soft-Dice loss
        loss_dice = soft_dice_loss(pred_cl, target_cl)

        total = self.centerline_weight * loss_center + self.dice_weight * loss_dice
        metrics: dict[str, float] = {
            "loss_center": float(loss_center.detach().item()),
            "loss_dice": float(loss_dice.detach().item()),
            "soft_dice": float(1.0 - loss_dice.detach().item()),
        }

        # 3. Undirected 3D tangent cosine loss (fixed-shape masked reduction, no dynamic indexing)
        if (
            self.tangent_cosine_weight > 0.0
            and "tangent_field" in outputs
            and "tangent_field" in batch
        ):
            fg_tan = (target_cl > self.tangent_fg_threshold).float().squeeze(1)  # (B, D, H, W)
            denom_tan = fg_tan.sum().clamp(min=1.0)
            cos_abs = (outputs["tangent_field"] * batch["tangent_field"]).sum(dim=1).abs()
            loss_tan = ((1.0 - cos_abs) * fg_tan).sum() / denom_tan
            total = total + self.tangent_cosine_weight * loss_tan
            metrics["loss_tan"] = float(loss_tan.detach().item())

        # 4. 3D Vesicle mask BCEWithLogits + Soft-Dice
        if (
            self.vesicle_mask_weight > 0.0
            and "vesicle_logits" in outputs
            and "vesicle_mask" in batch
        ):
            target_ves = batch["vesicle_mask"]
            bce = F.binary_cross_entropy_with_logits(outputs["vesicle_logits"], target_ves)
            ves_dice = soft_dice_loss(outputs["vesicle_mask"], target_ves)
            loss_ves = 0.5 * bce + 0.5 * ves_dice
            total = total + self.vesicle_mask_weight * loss_ves
            metrics["loss_ves"] = float(loss_ves.detach().item())

        # 5. Sub-diffraction bundle strand multiplicity regression (fixed-shape masked reduction)
        if (
            self.multiplicity_weight > 0.0
            and "multiplicity" in outputs
            and "multiplicity_field" in batch
        ):
            fg_m = (target_cl > self.multiplicity_fg_threshold).float()
            denom_m = fg_m.sum().clamp(min=1.0)
            pred_m = outputs["multiplicity"]
            target_m = batch["multiplicity_field"]
            err_l1 = F.smooth_l1_loss(pred_m, target_m, beta=0.2, reduction="none")
            loss_mult = (err_l1 * fg_m).sum() / denom_m
            mult_mae = ((pred_m - target_m).abs() * fg_m).sum() / denom_m
            total = total + self.multiplicity_weight * loss_mult
            metrics["loss_mult"] = float(loss_mult.detach().item())
            metrics["mult_mae"] = float(mult_mae.detach().item())

        metrics["loss_total"] = float(total.detach().item())
        return total, metrics
