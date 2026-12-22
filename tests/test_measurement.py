"""Unit tests for 3D B-spline arc-length integration, anisotropic heatmap skeletonization, and crossing decoupling."""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from vesicle_dna.postprocess.measurement import (
    extract_and_measure_nanotubes,
    fit_3d_bspline_and_measure_length,
)


def _rasterize_curves_to_heatmap(
    curves_zyx_um: list[np.ndarray],
    grid_size: tuple[int, int, int] = (32, 160, 160),
    voxel_size_um: tuple[float, float, float] = (1.0, 0.158, 0.158),
    sigma_um: float = 0.24,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize analytical 3D curves into an anisotropic 3D Gaussian centerline heatmap + tangent field."""
    dz, dy, dx = voxel_size_um
    d_dim, h_dim, w_dim = grid_size
    zz, yy, xx = np.meshgrid(
        (np.arange(d_dim) + 0.5) * dz,
        (np.arange(h_dim) + 0.5) * dy,
        (np.arange(w_dim) + 0.5) * dx,
        indexing="ij",
    )
    query = np.column_stack([zz.ravel(), yy.ravel(), xx.ravel()])

    pts_all = []
    tans_all = []
    for c in curves_zyx_um:
        grad = np.gradient(c, axis=0)
        norms = np.linalg.norm(grad, axis=1, keepdims=True)
        pts_all.append(c)
        tans_all.append(grad / np.maximum(norms, 1e-8))

    pts_cat = np.concatenate(pts_all, axis=0)
    tans_cat = np.concatenate(tans_all, axis=0)

    tree = cKDTree(pts_cat)
    dists, idxs = tree.query(query, k=1, distance_upper_bound=1.6)
    heat = np.zeros(len(query), dtype=np.float32)
    tan_flat = np.zeros((len(query), 3), dtype=np.float32)
    valid = np.isfinite(dists)
    heat[valid] = np.exp(-0.5 * (dists[valid] / sigma_um) ** 2).astype(np.float32)
    core = valid & (heat >= 0.20)
    tan_flat[core] = tans_cat[idxs[core]].astype(np.float32)

    return heat.reshape(grid_size), tan_flat.T.reshape((3, *grid_size))


def test_bspline_analytical_3d_line_arc_and_helix() -> None:
    # 1. Inclined 3D straight line
    p0 = np.array([4.0, 5.0, 6.0])
    p1 = np.array([18.0, 17.0, 15.0])
    true_line_len = float(np.linalg.norm(p1 - p0))
    t = np.linspace(0.0, 1.0, 80)[:, None]
    line_pts = (1.0 - t) * p0 + t * p1
    est_line_len, _ = fit_3d_bspline_and_measure_length(line_pts, smoothing_per_point=1e-4)
    assert abs(est_line_len - true_line_len) / true_line_len < 0.005

    # 2. 3D semicircle arc of radius R = 7.5 um -> L = pi * R
    radius = 7.5
    theta = np.linspace(0.0, math.pi, 100)
    arc_pts = np.column_stack([12.0 + 0.0 * theta, 12.0 + radius * np.sin(theta), 12.0 + radius * np.cos(theta)])
    true_arc_len = math.pi * radius
    est_arc_len, _ = fit_3d_bspline_and_measure_length(arc_pts, smoothing_per_point=1e-4)
    assert abs(est_arc_len - true_arc_len) / true_arc_len < 0.01

    # 3. 3D helix: r(t) = (c*t, R*sin(t), R*cos(t)), t in [0, 2*pi] -> L = 2*pi * sqrt(R^2 + c^2)
    r_h, c_h = 4.5, 2.2
    th = np.linspace(0.0, 2.0 * math.pi, 150)
    helix_pts = np.column_stack([4.0 + c_h * th, 12.0 + r_h * np.sin(th), 12.0 + r_h * np.cos(th)])
    true_helix_len = 2.0 * math.pi * math.sqrt(r_h ** 2 + c_h ** 2)
    est_helix_len, _ = fit_3d_bspline_and_measure_length(helix_pts, smoothing_per_point=1e-4)
    assert abs(est_helix_len - true_helix_len) / true_helix_len < 0.01


def test_end_to_end_inclined_line_and_crossing_decoupling() -> None:
    # Two stiff 3D nanotubes crossing right through the same central point (16.0, 12.5, 12.5) um!
    s = np.linspace(-7.0, 7.0, 240)
    curve_a = np.column_stack([16.0 + 0.45 * s, 12.5 + 0.85 * s, 12.5 + 0.27 * s])
    curve_b = np.column_stack([16.0 - 0.35 * s, 12.5 - 0.25 * s, 12.5 + 0.90 * s])
    len_a = float(np.linalg.norm(curve_a[-1] - curve_a[0]))
    len_b = float(np.linalg.norm(curve_b[-1] - curve_b[0]))

    heat, tan = _rasterize_curves_to_heatmap([curve_a, curve_b])
    res = extract_and_measure_nanotubes(
        centerline_vol=heat,
        voxel_size_um=(1.0, 0.158, 0.158),
        tangent_field=tan,
        min_length_um=2.0,
    )

    assert res.count == 2, f"Expected 2 decoupled crossing nanotubes, got {res.count} ({res.lengths_um})"
    gt_sorted = sorted([len_a, len_b], reverse=True)
    for pred_l, true_l in zip(res.lengths_um, gt_sorted):
        rel_err = abs(pred_l - true_l) / true_l
        assert rel_err < 0.08, f"Relative 3D length error too high: pred={pred_l:.2f}, true={true_l:.2f} ({rel_err:.3f})"


def test_subdiffraction_3tube_bundle_multiplicity_recovery() -> None:
    # Three nanotubes tightly bundled side-by-side (60 nm spacing < 200 nm diffraction limit)
    s = np.linspace(-6.0, 6.0, 200)
    c1 = np.column_stack([15.0 + 0.3 * s, 12.0 + 0.9 * s, 12.0 + 0.1 * s])
    c2 = c1 + np.array([0.0, 0.0, 0.05])
    c3 = c1 - np.array([0.0, 0.0, 0.05])
    single_len = float(np.linalg.norm(c1[-1] - c1[0]))

    heat, tan = _rasterize_curves_to_heatmap([c1, c2, c3])
    mult_field = np.where(heat > 0.10, 3.0, 1.0).astype(np.float32)

    res = extract_and_measure_nanotubes(
        centerline_vol=heat,
        voxel_size_um=(1.0, 0.158, 0.158),
        tangent_field=tan,
        multiplicity_field=mult_field,
        min_length_um=2.0,
    )
    assert res.count == 3, f"Expected 3 bundled strands, got {res.count}"
    assert abs(res.total_length_um - 3.0 * single_len) / (3.0 * single_len) < 0.08
