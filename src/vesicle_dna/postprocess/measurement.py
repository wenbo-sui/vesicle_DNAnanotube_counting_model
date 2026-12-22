"""3D smoothing B-spline curve fitting, Gauss-Legendre arc-length integration, and evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.ndimage import map_coordinates
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from vesicle_dna.postprocess.skeleton_3d import extract_decoupled_3d_polylines

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(64)
# Map Gauss-Legendre nodes from [-1, 1] to [0, 1]
_GL_U = 0.5 * (_GL_NODES + 1.0)
_GL_W = 0.5 * _GL_WEIGHTS


@dataclass
class VesicleMeasurementResult:
    """Measured DNA nanotube count, 3D arc lengths, and fitted 3D spline trajectories for one vesicle."""

    count: int
    lengths_um: list[float]
    total_length_um: float
    spline_curves_um: list[np.ndarray]
    raw_polylines_um: list[np.ndarray]
    curve_multiplicities: list[int] | None = None


def fit_3d_bspline_and_measure_length(
    points_zyx_um: np.ndarray,
    smoothing_per_point: float = 0.004,
    num_eval_points: int = 128,
) -> tuple[float, np.ndarray]:
    """Fit a 3D cubic smoothing B-spline to an ordered point sequence (N, 3) in um and integrate arc length.

    Uses 64-point Gauss-Legendre quadrature on ||dr/du||_2 over u in [0, 1] to eliminate discrete
    voxel staircase bias while accurately preserving curvature length.
    """
    pts = np.asarray(points_zyx_um, dtype=np.float64)
    if len(pts) < 2:
        return 0.0, pts.astype(np.float32)

    # Filter consecutive near-duplicate points
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.r_[True, diffs > 1e-4]
    pts = pts[keep]
    if len(pts) < 2:
        return 0.0, pts.astype(np.float32)
    if len(pts) == 2:
        length = float(np.linalg.norm(pts[1] - pts[0]))
        t = np.linspace(0.0, 1.0, max(2, num_eval_points))[:, None]
        line = (1.0 - t) * pts[0] + t * pts[1]
        return length, line.astype(np.float32)

    # Chord-length parameterization in [0, 1]
    seg_d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg_d)]
    total_chord = float(cum[-1])
    if total_chord <= 1e-5:
        return 0.0, pts[:1].astype(np.float32)
    u_param = cum / total_chord

    degree = min(3, len(pts) - 1)
    s_val = max(0.0, float(smoothing_per_point) * len(pts))

    try:
        tck, _ = splprep([pts[:, 0], pts[:, 1], pts[:, 2]], u=u_param, k=degree, s=s_val)
        derivs = np.column_stack(splev(_GL_U, tck, der=1))  # (64, 3)
        speeds = np.linalg.norm(derivs, axis=1)
        arc_length = float(np.sum(_GL_W * speeds))

        u_dense = np.linspace(0.0, 1.0, num_eval_points)
        curve_dense = np.column_stack(splev(u_dense, tck, der=0)).astype(np.float32)
        return arc_length, curve_dense
    except Exception:
        return total_chord, pts.astype(np.float32)


def _sample_multiplicity_along_curve(
    curve_zyx_um: np.ndarray,
    multiplicity_field: np.ndarray,
    centerline_vol: np.ndarray,
    voxel_size_um: Sequence[float],
) -> np.ndarray:
    """Sample strand multiplicity (>= 1.0) along a 3D curve using foreground-weighted trilinear interpolation
    so adjacent background Z-slices (where multiplicity=1.0) do not dilute inclined multi-strand bundles.
    """
    dz, dy, dx = float(voxel_size_um[0]), float(voxel_size_um[1]), float(voxel_size_um[2])
    coords_vox = np.vstack(
        [
            curve_zyx_um[:, 0] / dz - 0.5,
            curve_zyx_um[:, 1] / dy - 0.5,
            curve_zyx_um[:, 2] / dx - 0.5,
        ]
    )
    mult_clamped = np.clip(np.asarray(multiplicity_field, dtype=np.float32), 1.0, 8.0)
    fg_weight = np.maximum(np.asarray(centerline_vol, dtype=np.float32), 1e-3) ** 1.5
    num = map_coordinates(mult_clamped * fg_weight, coords_vox, order=1, mode="nearest")
    den = map_coordinates(fg_weight, coords_vox, order=1, mode="nearest")
    return np.clip(num / np.maximum(den, 1e-6), 1.0, 8.0)


def extract_and_measure_nanotubes(
    centerline_vol: np.ndarray,
    voxel_size_um: Sequence[float] = (1.0, 0.158, 0.158),
    tangent_field: np.ndarray | None = None,
    vesicle_mask: np.ndarray | None = None,
    multiplicity_field: np.ndarray | None = None,
    low_threshold: float = 0.14,
    high_threshold: float = 0.30,
    min_length_um: float = 2.8,
    spur_min_length_um: float = 0.95,
    max_bridge_dist_um: float = 2.8,
    max_turn_deg: float = 62.0,
    smoothing_per_point: float = 0.015,
    bundle_percentile: float = 65.0,
    bundle_step_threshold: float = 0.45,
    multiplicity_alpha: float = 1.15,
) -> VesicleMeasurementResult:
    """Full 3D postprocessing pipeline: heatmap -> decoupled 3D polylines -> B-splines -> bundle-aware count & lengths."""
    polylines = extract_decoupled_3d_polylines(
        centerline_vol=centerline_vol,
        voxel_size_um=voxel_size_um,
        tangent_field=tangent_field,
        vesicle_mask=vesicle_mask,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        spur_min_length_um=spur_min_length_um,
        max_bridge_dist_um=max_bridge_dist_um,
        max_turn_deg=max_turn_deg,
    )

    measured_curves: list[tuple[float, float, int, np.ndarray, np.ndarray]] = []
    for poly in polylines:
        geom_len_um, spline_pts = fit_3d_bspline_and_measure_length(
            poly,
            smoothing_per_point=smoothing_per_point,
        )
        if geom_len_um < min_length_um:
            continue

        if multiplicity_field is not None and len(spline_pts) >= 2:
            m_prof = _sample_multiplicity_along_curve(spline_pts, multiplicity_field, centerline_vol, voxel_size_um)
            seg_ds = np.linalg.norm(np.diff(spline_pts, axis=0), axis=1)
            seg_m = 0.5 * (m_prof[:-1] + m_prof[1:])
            chord_sum = float(np.sum(seg_ds))
            mean_m = float(np.sum(seg_m * seg_ds) / chord_sum) if chord_sum > 1e-6 else float(np.mean(m_prof))
            eff_m = 1.0 + float(multiplicity_alpha) * max(0.0, mean_m - 1.0)
            weighted_len_um = geom_len_um * max(1.0, eff_m)
            # Quantize sustained strand multiplicity: m_q >= 1 + bundle_step_threshold -> >=2 strands
            m_q = float(np.percentile(m_prof, bundle_percentile))
            n_strands = max(1, 1 + int(np.floor(max(0.0, m_q - 1.0) + (1.0 - bundle_step_threshold))))
        else:
            weighted_len_um = geom_len_um
            n_strands = 1

        measured_curves.append((weighted_len_um, geom_len_um, n_strands, spline_pts, poly.astype(np.float32)))

    # Sort skeleton curves descending by encapsulated length
    measured_curves.sort(key=lambda item: item[0], reverse=True)

    individual_lengths: list[float] = []
    splines: list[np.ndarray] = []
    raws: list[np.ndarray] = []
    curve_mults: list[int] = []
    total_encapsulated_um = 0.0

    for w_len, g_len, n_str, sp, rw in measured_curves:
        total_encapsulated_um += w_len
        splines.append(sp)
        raws.append(rw)
        curve_mults.append(n_str)
        per_strand_len = round(w_len / n_str, 4)
        for _ in range(n_str):
            individual_lengths.append(per_strand_len)

    individual_lengths.sort(reverse=True)

    return VesicleMeasurementResult(
        count=len(individual_lengths),
        lengths_um=individual_lengths,
        total_length_um=round(float(total_encapsulated_um), 4),
        spline_curves_um=splines,
        raw_polylines_um=raws,
        curve_multiplicities=curve_mults,
    )


def compute_sample_evaluation_metrics(
    pred_centerline: np.ndarray,
    gt_centerline: np.ndarray,
    pred_result: VesicleMeasurementResult,
    gt_curves_um: list[np.ndarray],
    gt_lengths_um: Sequence[float],
    centerline_tolerance_um: float = 0.65,
    match_max_dist_um: float = 2.0,
) -> dict[str, Any]:
    """Compute 3D reconstruction, counting, single-tube length, and total-length metrics for one vesicle."""
    # 1. 3D Soft-Dice
    inter = float(np.sum(pred_centerline * gt_centerline))
    denom = float(np.sum(pred_centerline ** 2) + np.sum(gt_centerline ** 2))
    soft_dice = (2.0 * inter + 1e-5) / (denom + 1e-5)

    # 2. 3D Centerline F1 within `centerline_tolerance_um`
    gt_n = len(gt_curves_um)
    pred_n = pred_result.count
    if gt_n == 0 and pred_n == 0:
        cl_f1 = 1.0
    elif gt_n == 0 or pred_n == 0:
        cl_f1 = 0.0
    else:
        gt_pts = np.concatenate(gt_curves_um, axis=0)
        pr_pts = np.concatenate(pred_result.spline_curves_um, axis=0)
        d_pr_to_gt, _ = cKDTree(gt_pts).query(pr_pts, k=1)
        d_gt_to_pr, _ = cKDTree(pr_pts).query(gt_pts, k=1)
        prec = float(np.mean(d_pr_to_gt <= centerline_tolerance_um))
        rec = float(np.mean(d_gt_to_pr <= centerline_tolerance_um))
        cl_f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # 3. Counting metrics
    abs_count_err = abs(pred_n - gt_n)
    exact_match = int(pred_n == gt_n)
    within_one = int(abs_count_err <= 1)

    # 4. Total length relative error (defined on non-empty GT vesicles)
    gt_total = float(sum(gt_lengths_um))
    pred_total = pred_result.total_length_um
    total_len_rel_err = (abs(pred_total - gt_total) / gt_total) if gt_total > 1e-4 else None

    # 5. Hungarian curve-to-curve matching for single-nanotube relative length error
    # Expand bundled skeleton curves by their estimated strand multiplicity so each strand can match a GT tube
    matched_rel_errors: list[float] = []
    expanded_pred_curves: list[np.ndarray] = []
    if pred_result.curve_multiplicities is not None and len(pred_result.curve_multiplicities) == len(
        pred_result.spline_curves_um
    ):
        for c_pts, mult in zip(pred_result.spline_curves_um, pred_result.curve_multiplicities):
            for _ in range(max(1, int(mult))):
                expanded_pred_curves.append(c_pts)
    else:
        expanded_pred_curves = list(pred_result.spline_curves_um)

    if gt_n > 0 and len(expanded_pred_curves) > 0 and len(expanded_pred_curves) == len(pred_result.lengths_um):
        n_exp = len(expanded_pred_curves)
        cost = np.zeros((n_exp, gt_n), dtype=np.float64)
        gt_trees = [cKDTree(c) for c in gt_curves_um]
        pr_trees = [cKDTree(c) for c in expanded_pred_curves]
        for i, pr_c in enumerate(expanded_pred_curves):
            for j, gt_c in enumerate(gt_curves_um):
                d1, _ = gt_trees[j].query(pr_c, k=1)
                d2, _ = pr_trees[i].query(gt_c, k=1)
                cost[i, j] = 0.5 * (float(np.mean(d1)) + float(np.mean(d2)))
        r_ind, c_ind = linear_sum_assignment(cost)
        for r, c in zip(r_ind, c_ind):
            if cost[r, c] <= match_max_dist_um and gt_lengths_um[c] > 1e-4:
                rel_e = abs(pred_result.lengths_um[r] - float(gt_lengths_um[c])) / float(gt_lengths_um[c])
                matched_rel_errors.append(rel_e)

    return {
        "soft_dice": soft_dice,
        "centerline_f1": cl_f1,
        "true_count": gt_n,
        "pred_count": pred_n,
        "abs_count_err": abs_count_err,
        "exact_match": exact_match,
        "within_one": within_one,
        "gt_total_length_um": round(gt_total, 4),
        "pred_total_length_um": round(pred_total, 4),
        "total_length_rel_err": total_len_rel_err,
        "matched_single_tube_rel_errors": matched_rel_errors,
    }
