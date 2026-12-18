"""2D/3D projection and multi-panel diagnostic visualization utilities for simulated Z-stacks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vesicle_dna.simulation.generator import SimulatedTrainingSample


def save_sample_preview(sample: SimulatedTrainingSample, out_path: str | Path) -> Path:
    """Save a 6-panel diagnostic PNG showing 2D input, optical Z-slices/MIP, clean 3D targets, and 3D curves."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    meta = sample.metadata
    d_dim, h_dim, w_dim = sample.clean_zstack.shape
    dz, dy, dx = meta["voxel_size_um"]
    fz = int(meta["focus_z_idx"])
    alt_z = min(d_dim - 1, max(0, int(round(meta["vesicle_center_um"][0] / dz + 3))))
    if alt_z == fz:
        alt_z = min(d_dim - 1, fz + 4)

    fig = plt.figure(figsize=(18, 3.4))

    # 1. Input 2D focal photograph
    ax1 = fig.add_subplot(1, 6, 1)
    ax1.imshow(sample.image_2d, cmap="gray", vmin=0.0, vmax=1.0)
    ax1.set_title(f"2D Input (z={fz}, {meta['focus_z_um']:.1f} um)", fontsize=9.5)
    ax1.axis("off")

    # 2. Another slice of simulated optical Z-stack
    ax2 = fig.add_subplot(1, 6, 2)
    ax2.imshow(sample.optical_zstack[alt_z], cmap="gray", vmin=0.0, vmax=1.0)
    ax2.set_title(f"Optical Z-Slice (z={alt_z})", fontsize=9.5)
    ax2.axis("off")

    # 3. Simulated Optical Z-Stack MIP
    ax3 = fig.add_subplot(1, 6, 3)
    ax3.imshow(sample.optical_zstack.max(axis=0), cmap="gray", vmin=0.0, vmax=1.0)
    ax3.set_title("Optical Z-Stack MIP (XY)", fontsize=9.5)
    ax3.axis("off")

    # 4. Ground-Truth Clean 3D Z-Stack MIP (XY)
    ax4 = fig.add_subplot(1, 6, 4)
    ax4.imshow(sample.clean_zstack.max(axis=0), cmap="magma", vmin=0.0, vmax=1.0)
    ax4.set_title(f"Clean 3D Target XY (N={meta['true_count']})", fontsize=9.5)
    ax4.axis("off")

    # 5. Ground-Truth Clean 3D Z-Stack Side MIP (XZ) with physical aspect ratio
    ax5 = fig.add_subplot(1, 6, 5)
    xz_mip = sample.clean_zstack.max(axis=1)  # (D, W)
    ax5.imshow(
        xz_mip,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
        aspect=dz / dx,
        origin="lower",
    )
    ax5.axhline(fz, color="cyan", linestyle="--", linewidth=1.0, label="Focus Z")
    ax5.set_title("Clean 3D Side MIP (XZ)", fontsize=9.5)
    ax5.set_xlabel("X (px)", fontsize=8)
    ax5.set_ylabel("Z slice", fontsize=8)

    # 6. 3D Wireframe Vesicle + Colored DNA Nanotube Curves
    ax6 = fig.add_subplot(1, 6, 6, projection="3d")
    cz, cy, cx = meta["vesicle_center_um"]
    rz, ry, rx = meta["vesicle_radii_um"]

    u = np.linspace(0, 2 * np.pi, 24)
    v = np.linspace(0, np.pi, 14)
    sx = cx + rx * np.outer(np.cos(u), np.sin(v))
    sy = cy + ry * np.outer(np.sin(u), np.sin(v))
    sz = cz + rz * np.outer(np.ones_like(u), np.cos(v))
    ax6.plot_wireframe(sx, sy, sz, color="steelblue", alpha=0.18, linewidth=0.5)

    cmap = plt.get_cmap("tab20")
    for idx, curve in enumerate(sample.nanotube_curves_um):
        color = cmap(idx % 20)
        ax6.plot(curve[:, 2], curve[:, 1], curve[:, 0], color=color, linewidth=1.6)

    ax6.set_xlim(0, w_dim * dx)
    ax6.set_ylim(0, h_dim * dy)
    ax6.set_zlim(0, d_dim * dz)
    ax6.set_title(
        f"3D GT: N={meta['true_count']}, L_sum={meta['total_length_um']:.1f} um",
        fontsize=9.5,
    )
    ax6.tick_params(labelsize=6)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
