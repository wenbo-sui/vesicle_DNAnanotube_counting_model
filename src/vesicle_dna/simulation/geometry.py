"""3D geometry generation: ellipsoidal oleic acid vesicle confinement and Worm-Like Chain (WLC) DNA nanotubes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree


@dataclass
class SimulatedVesicleGeometry:
    """Ground-truth 3D vesicle and DNA nanotube geometry + voxelized 3D target volumes."""

    grid_size: tuple[int, int, int]          # (D, H, W)
    voxel_size_um: tuple[float, float, float]  # (dz, dy, dx)
    vesicle_center_um: np.ndarray            # (z, y, x) in um
    vesicle_radii_um: np.ndarray             # (rz, ry, rx) in um
    nanotube_curves_um: list[np.ndarray]     # List of (M_i, 3) arrays in (z, y, x) um
    true_lengths_um: list[float]             # Exact 3D arc length of each nanotube in um
    persistence_lengths_um: list[float]      # Sampled Lp of each nanotube in um
    clean_zstack: np.ndarray                 # (D, H, W) float32 in [0, 1], ideal 3D centerline heatmap
    multiplicity_field: np.ndarray           # (D, H, W) float32 >= 1.0, local strand multiplicity (1=single, 2=pair, 3=triplet...)
    tangent_field: np.ndarray                # (3, D, H, W) float32, unit tangent (tz, ty, tx) on tubes
    instance_mask: np.ndarray                # (D, H, W) uint16, 0=bg, 1..N=nanotube instance ID
    vesicle_mask: np.ndarray                 # (D, H, W) float32 in {0.0, 1.0}, 3D vesicle interior mask
    fluorescence_3d: np.ndarray              # (D, H, W) float32, physical 3D fluorophore density for PSF

    @property
    def true_count(self) -> int:
        return len(self.nanotube_curves_um)

    @property
    def total_length_um(self) -> float:
        return float(sum(self.true_lengths_um))


def _random_unit_vector(rng: np.random.Generator) -> np.ndarray:
    v = rng.normal(size=3)
    norm = float(np.linalg.norm(v))
    while norm < 1e-8:
        v = rng.normal(size=3)
        norm = float(np.linalg.norm(v))
    return v / norm


def _orthonormal_perp_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return two unit vectors (e1, e2) perpendicular to unit vector u."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2


def generate_confined_wlc_curve(
    center_um: np.ndarray,
    radii_um: np.ndarray,
    contour_length_um: float,
    persistence_length_um: float,
    step_size_um: float,
    wall_affinity: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate a 3D semi-flexible Worm-Like Chain (WLC) DNA nanotube confined inside an ellipsoid.

    Uses exact 3D WLC angular variance <theta^2> = 2 * ds / Lp and smooth tangential elastic deflection
    near the inner vesicle membrane so longer filaments naturally curve along the spherical wall.
    """
    num_steps = max(4, int(round(contour_length_um / step_size_um)))
    q_soft = 0.86
    q_max = 0.955

    # Sample initial point inside ellipsoid
    dir_init = _random_unit_vector(rng)
    if wall_affinity:
        radial_frac = float(rng.uniform(0.78, 0.92))
    else:
        radial_frac = float((rng.uniform(0.0, 1.0) ** (1.0 / 3.0)) * 0.85)
    pos = center_um + radial_frac * radii_um * dir_init

    # Sample initial unit tangent
    u = _random_unit_vector(rng)
    if wall_affinity:
        # Project initial tangent mostly parallel to the inner vesicle wall
        normal = (pos - center_um) / (radii_um ** 2)
        normal /= np.linalg.norm(normal) + 1e-12
        u = u - np.dot(u, normal) * normal + rng.uniform(-0.15, 0.15) * normal
        u /= np.linalg.norm(u) + 1e-12

    points = np.empty((num_steps + 1, 3), dtype=np.float64)
    points[0] = pos

    angular_sigma = np.sqrt(step_size_um / max(persistence_length_um, 0.2))

    for k in range(num_steps):
        e1, e2 = _orthonormal_perp_basis(u)
        d1, d2 = rng.normal(0.0, angular_sigma, size=2)
        u_cand = u + d1 * e1 + d2 * e2
        u_cand /= np.linalg.norm(u_cand) + 1e-12

        next_pos = pos + step_size_um * u_cand
        rel = (next_pos - center_um) / radii_um
        q = float(np.linalg.norm(rel))

        if q > q_soft:
            # Outward unit normal of the ellipsoid surface: grad(||(r-c)/R||^2)
            normal = (next_pos - center_um) / (radii_um ** 2)
            normal /= np.linalg.norm(normal) + 1e-12
            outward_dot = float(np.dot(u_cand, normal))

            penetration = min(1.5, max(0.0, (q - q_soft) / (q_max - q_soft)))
            if outward_dot > 0.0:
                # Smoothly remove outward normal velocity and glide tangentially along curved membrane
                damp = min(1.0, penetration ** 1.3)
                u_cand = u_cand - (damp * outward_dot) * normal
            if q > q_max:
                # Soft inward restoring push if pressing into the lipid wall
                u_cand = u_cand - 0.35 * (q - q_max + 0.05) * normal

            u_norm = float(np.linalg.norm(u_cand))
            if u_norm < 1e-8:
                u_cand = -normal
            else:
                u_cand /= u_norm

            next_pos = pos + step_size_um * u_cand
            rel_after = (next_pos - center_um) / radii_um
            q_after = float(np.linalg.norm(rel_after))
            if q_after > q_max:
                next_pos = center_um + (q_max / q_after) * (next_pos - center_um)
                diff = next_pos - pos
                diff_norm = float(np.linalg.norm(diff))
                if diff_norm > 1e-9:
                    u_cand = diff / diff_norm

        pos = next_pos
        u = u_cand
        points[k + 1] = pos

    return points


def _grow_wlc_branch_from_state(
    start_pos: np.ndarray,
    start_tangent: np.ndarray,
    num_steps: int,
    center_um: np.ndarray,
    radii_um: np.ndarray,
    persistence_length_um: float,
    step_size_um: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Grow a confined WLC free tail of `num_steps` segments starting from (start_pos, start_tangent)."""
    if num_steps <= 0:
        return np.empty((0, 3), dtype=np.float64)

    q_soft = 0.86
    q_max = 0.955
    pos = start_pos.copy()
    u = start_tangent / (np.linalg.norm(start_tangent) + 1e-12)
    # Small initial splay perturbation so a peeling-off strand smoothly diverges from the bundle
    e1_0, e2_0 = _orthonormal_perp_basis(u)
    splay = float(rng.uniform(0.10, 0.28))
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    u = u + splay * (np.cos(phi) * e1_0 + np.sin(phi) * e2_0)
    u /= np.linalg.norm(u) + 1e-12

    angular_sigma = np.sqrt(step_size_um / max(persistence_length_um, 0.2))
    out = np.empty((num_steps, 3), dtype=np.float64)

    for k in range(num_steps):
        e1, e2 = _orthonormal_perp_basis(u)
        d1, d2 = rng.normal(0.0, angular_sigma, size=2)
        u_cand = u + d1 * e1 + d2 * e2
        u_cand /= np.linalg.norm(u_cand) + 1e-12

        next_pos = pos + step_size_um * u_cand
        rel = (next_pos - center_um) / radii_um
        q = float(np.linalg.norm(rel))
        if q > q_soft:
            normal = (next_pos - center_um) / (radii_um ** 2)
            normal /= np.linalg.norm(normal) + 1e-12
            outward_dot = float(np.dot(u_cand, normal))
            penetration = min(1.5, max(0.0, (q - q_soft) / (q_max - q_soft)))
            if outward_dot > 0.0:
                u_cand = u_cand - (min(1.0, penetration ** 1.3) * outward_dot) * normal
            if q > q_max:
                u_cand = u_cand - 0.35 * (q - q_max + 0.05) * normal
            u_norm = float(np.linalg.norm(u_cand))
            u_cand = (-normal) if u_norm < 1e-8 else (u_cand / u_norm)
            next_pos = pos + step_size_um * u_cand
            rel_after = (next_pos - center_um) / radii_um
            q_after = float(np.linalg.norm(rel_after))
            if q_after > q_max:
                next_pos = center_um + (q_max / q_after) * (next_pos - center_um)
                diff = next_pos - pos
                dn = float(np.linalg.norm(diff))
                if dn > 1e-9:
                    u_cand = diff / dn

        pos = next_pos
        u = u_cand
        out[k] = pos
    return out


def generate_bundled_follower_curve(
    parent_curve: np.ndarray,
    center_um: np.ndarray,
    radii_um: np.ndarray,
    contour_length_um: float,
    persistence_length_um: float,
    step_size_um: float,
    overlap_frac_range: tuple[float, float],
    lateral_offset_um: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a nanotube that co-bundles sub-diffractionally along part/most of `parent_curve`
    (e.g. cortical wall bundle) and optionally peels off into independent WLC free ends (Y-forks).
    """
    total_steps = max(4, int(round(contour_length_um / step_size_um)))
    parent_steps = len(parent_curve) - 1
    ov_frac = float(rng.uniform(overlap_frac_range[0], overlap_frac_range[1]))
    shared_steps = max(3, min(parent_steps, int(round(total_steps * ov_frac))))

    start_idx = int(rng.integers(0, max(1, parent_steps - shared_steps + 1)))
    end_idx = start_idx + shared_steps
    shared_seg = parent_curve[start_idx : end_idx + 1].copy()
    if rng.uniform() < 0.5:
        shared_seg = shared_seg[::-1].copy()

    # Apply smooth sub-diffraction (~60 nm) lateral offset projected inward so bundle stays inside vesicle
    tans = _compute_curve_tangents(shared_seg).astype(np.float64)
    e1_init, e2_init = _orthonormal_perp_basis(tans[0])
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    offset_dir = np.cos(angle) * e1_init + np.sin(angle) * e2_init
    offset_mag = float(rng.uniform(0.5 * lateral_offset_um, 1.25 * lateral_offset_um))

    q_max = 0.955
    for i in range(len(shared_seg)):
        # Parallel-transport offset perpendicular to local tangent
        offset_dir = offset_dir - np.dot(offset_dir, tans[i]) * tans[i]
        nrm = float(np.linalg.norm(offset_dir))
        if nrm > 1e-8:
            offset_dir /= nrm
        cand = shared_seg[i] + offset_mag * offset_dir
        rel = (cand - center_um) / radii_um
        q = float(np.linalg.norm(rel))
        if q > q_max:
            cand = center_um + (q_max / q) * (cand - center_um)
        shared_seg[i] = cand

    rem_steps = max(0, total_steps - shared_steps)
    left_steps = int(rng.integers(0, rem_steps + 1)) if rem_steps > 0 else 0
    right_steps = rem_steps - left_steps

    parts: list[np.ndarray] = []
    if left_steps > 0:
        t_back = -(shared_seg[1] - shared_seg[0])
        left_branch = _grow_wlc_branch_from_state(
            start_pos=shared_seg[0],
            start_tangent=t_back,
            num_steps=left_steps,
            center_um=center_um,
            radii_um=radii_um,
            persistence_length_um=persistence_length_um,
            step_size_um=step_size_um,
            rng=rng,
        )
        parts.append(left_branch[::-1])

    parts.append(shared_seg)

    if right_steps > 0:
        t_fwd = shared_seg[-1] - shared_seg[-2]
        right_branch = _grow_wlc_branch_from_state(
            start_pos=shared_seg[-1],
            start_tangent=t_fwd,
            num_steps=right_steps,
            center_um=center_um,
            radii_um=radii_um,
            persistence_length_um=persistence_length_um,
            step_size_um=step_size_um,
            rng=rng,
        )
        parts.append(right_branch)

    return np.concatenate(parts, axis=0)


def _splat_trilinear(
    volume: np.ndarray,
    points_zyx_um: np.ndarray,
    weights: np.ndarray,
    voxel_size_um: tuple[float, float, float],
) -> None:
    """Sub-voxel trilinear splatting of point fluorophores into a 3D volume (in-place)."""
    d_max, h_max, w_max = volume.shape
    dz, dy, dx = voxel_size_um

    # Convert physical um coordinates to continuous voxel center coordinates
    vz = points_zyx_um[:, 0] / dz - 0.5
    vy = points_zyx_um[:, 1] / dy - 0.5
    vx = points_zyx_um[:, 2] / dx - 0.5

    iz0 = np.floor(vz).astype(np.int32)
    iy0 = np.floor(vy).astype(np.int32)
    ix0 = np.floor(vx).astype(np.int32)

    fz = (vz - iz0).astype(np.float32)
    fy = (vy - iy0).astype(np.float32)
    fx = (vx - ix0).astype(np.float32)

    for oz, wz in ((0, 1.0 - fz), (1, fz)):
        zz = iz0 + oz
        valid_z = (zz >= 0) & (zz < d_max)
        for oy, wy in ((0, 1.0 - fy), (1, fy)):
            yy = iy0 + oy
            valid_zy = valid_z & (yy >= 0) & (yy < h_max)
            for ox, wx in ((0, 1.0 - fx), (1, fx)):
                xx = ix0 + ox
                valid = valid_zy & (xx >= 0) & (xx < w_max)
                if np.any(valid):
                    w_total = (weights[valid] * wz[valid] * wy[valid] * wx[valid]).astype(np.float32)
                    np.add.at(volume, (zz[valid], yy[valid], xx[valid]), w_total)


def _compute_curve_tangents(curve_um: np.ndarray) -> np.ndarray:
    """Compute unit tangent vectors (M, 3) along a 3D polyline using central differences."""
    tangents = np.zeros_like(curve_um, dtype=np.float32)
    if len(curve_um) < 2:
        tangents[:, 2] = 1.0
        return tangents
    tangents[1:-1] = curve_um[2:] - curve_um[:-2]
    tangents[0] = curve_um[1] - curve_um[0]
    tangents[-1] = curve_um[-1] - curve_um[-2]
    norms = np.linalg.norm(tangents, axis=1, keepdims=True)
    tangents = tangents / np.maximum(norms, 1e-9)
    return tangents.astype(np.float32)


def simulate_vesicle_geometry(
    config: dict[str, Any],
    rng: np.random.Generator | None = None,
    override_count: int | None = None,
) -> SimulatedVesicleGeometry:
    """Generate a complete 3D oleic acid vesicle + WLC DNA nanotubes sample and ground-truth 3D volumes."""
    if rng is None:
        rng = np.random.default_rng()

    vol_cfg = config["volume"]
    ves_cfg = config["vesicle"]
    nt_cfg = config["nanotube"]

    grid_size = tuple(int(v) for v in vol_cfg["grid_size"])  # (D, H, W)
    voxel_size = tuple(float(v) for v in vol_cfg["voxel_size_um"])  # (dz, dy, dx)
    d_dim, h_dim, w_dim = grid_size
    dz, dy, dx = voxel_size

    fov_um = np.array([d_dim * dz, h_dim * dy, w_dim * dx], dtype=np.float64)

    # 1. Sample 3D ellipsoidal vesicle radii and center so the vesicle stays fully inside the 3D volume
    base_r = float(rng.uniform(*ves_cfg["radius_range_um"]))
    scale_range = ves_cfg.get("ellipsoid_scale_range", [0.9, 1.08])
    z_aspect = float(rng.uniform(*ves_cfg.get("z_aspect_range", [0.8, 1.0])))

    ry = min(base_r * float(rng.uniform(*scale_range)), 0.42 * fov_um[1])
    rx = min(base_r * float(rng.uniform(*scale_range)), 0.42 * fov_um[2])
    rz = min(base_r * z_aspect, 0.40 * fov_um[0])
    radii_um = np.array([rz, ry, rx], dtype=np.float64)

    jitter_xy = float(ves_cfg.get("center_jitter_xy_um", 2.5))
    max_jy = max(0.0, min(jitter_xy, 0.46 * fov_um[1] - ry))
    max_jx = max(0.0, min(jitter_xy, 0.46 * fov_um[2] - rx))
    max_jz = max(0.0, min(1.5, 0.45 * fov_um[0] - rz))

    center_um = np.array(
        [
            0.5 * fov_um[0] + rng.uniform(-max_jz, max_jz),
            0.5 * fov_um[1] + rng.uniform(-max_jy, max_jy),
            0.5 * fov_um[2] + rng.uniform(-max_jx, max_jx),
        ],
        dtype=np.float64,
    )

    # 2. Compute 3D vesicle lumen mask & membrane shell fluorescence
    zz = (np.arange(d_dim, dtype=np.float32) + 0.5) * dz
    yy = (np.arange(h_dim, dtype=np.float32) + 0.5) * dy
    xx = (np.arange(w_dim, dtype=np.float32) + 0.5) * dx

    nz2 = ((zz[:, None, None] - center_um[0]) / radii_um[0]) ** 2
    ny2 = ((yy[None, :, None] - center_um[1]) / radii_um[1]) ** 2
    nx2 = ((xx[None, None, :] - center_um[2]) / radii_um[2]) ** 2
    ellipsoid_r = np.sqrt(nz2 + ny2 + nx2, dtype=np.float32)

    vesicle_mask = (ellipsoid_r <= 1.0).astype(np.float32)

    lumen_amp = float(rng.uniform(*ves_cfg.get("lumen_intensity_range", [0.04, 0.15])))
    mem_amp = float(rng.uniform(*ves_cfg.get("membrane_intensity_range", [0.02, 0.08])))
    mem_thick_um = float(ves_cfg.get("membrane_thickness_um", 0.35))
    mean_radius = float(np.mean(radii_um))
    mem_sigma_norm = max(0.02, mem_thick_um / max(mean_radius, 1.0))

    # Physical 3D fluorescence emission volume (before PSF convolution)
    membrane_shell = np.exp(-0.5 * ((ellipsoid_r - 0.98) / mem_sigma_norm) ** 2).astype(np.float32)
    fluorescence_3d = lumen_amp * vesicle_mask + mem_amp * membrane_shell

    # 3. Sample DNA nanotube count and 3D WLC trajectories
    if override_count is not None:
        n_tubes = int(override_count)
    else:
        empty_prob = float(nt_cfg.get("empty_vesicle_prob", 0.05))
        if rng.uniform() < empty_prob:
            n_tubes = 0
        else:
            c_min, c_max = nt_cfg["count_range"]
            n_tubes = int(rng.integers(c_min, c_max + 1))

    step_size_um = float(nt_cfg.get("step_size_um", 0.06))
    gt_sigma_um = float(nt_cfg.get("gt_centerline_sigma_um", 0.24))
    wall_prob = float(nt_cfg.get("wall_affinity_prob", 0.60))
    bundle_prob = float(nt_cfg.get("bundle_prob", 0.45))
    bundle_ov_range = tuple(float(v) for v in nt_cfg.get("bundle_overlap_frac_range", [0.50, 0.96]))
    bundle_lat_um = float(nt_cfg.get("bundle_lateral_offset_um", 0.06))
    lp_range = nt_cfg.get("persistence_length_range_um", [3.5, 8.0])
    len_range = nt_cfg["length_range_um"]
    int_range = nt_cfg.get("tube_intensity_range", [0.88, 1.12])
    along_var = float(nt_cfg.get("along_tube_variation", 0.12))

    curves_um: list[np.ndarray] = []
    wall_flags: list[bool] = []
    true_lengths: list[float] = []
    lps_um: list[float] = []

    all_pts_list: list[np.ndarray] = []
    all_tan_list: list[np.ndarray] = []
    all_id_list: list[np.ndarray] = []

    # Scale splat weight so peak voxel intensity of a single horizontal tube is ~1.0 before PSF
    points_per_xy_pixel = max(1.0, dx / step_size_um)
    tube_emission_vol = np.zeros(grid_size, dtype=np.float32)

    for idx in range(n_tubes):
        tube_id = idx + 1
        target_len = float(rng.uniform(*len_range))
        lp = float(rng.uniform(*lp_range))

        if idx > 0 and bundle_prob > 0.0 and rng.uniform() < bundle_prob:
            # Prefer bundling onto cortical wall-affiliated tubes (realistic cortical ring/bundle formation)
            wall_parents = [i for i, wf in enumerate(wall_flags) if wf]
            parent_idx = int(rng.choice(wall_parents)) if wall_parents else int(rng.integers(0, len(curves_um)))
            curve = generate_bundled_follower_curve(
                parent_curve=curves_um[parent_idx].astype(np.float64),
                center_um=center_um,
                radii_um=radii_um,
                contour_length_um=target_len,
                persistence_length_um=lp,
                step_size_um=step_size_um,
                overlap_frac_range=bundle_ov_range,
                lateral_offset_um=bundle_lat_um,
                rng=rng,
            )
            wall_flags.append(wall_flags[parent_idx])
        else:
            wall_aff = bool(rng.uniform() < wall_prob)
            curve = generate_confined_wlc_curve(
                center_um=center_um,
                radii_um=radii_um,
                contour_length_um=target_len,
                persistence_length_um=lp,
                step_size_um=step_size_um,
                wall_affinity=wall_aff,
                rng=rng,
            )
            wall_flags.append(wall_aff)
        seg_lengths = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        exact_len = float(np.sum(seg_lengths))

        curves_um.append(curve.astype(np.float32))
        true_lengths.append(exact_len)
        lps_um.append(lp)

        # Fluorophore brightness along this nanotube
        base_brightness = float(rng.uniform(*int_range))
        if along_var > 0.0 and len(curve) > 6:
            raw_mod = rng.normal(0.0, 1.0, size=len(curve))
            smooth_mod = gaussian_filter1d(raw_mod, sigma=max(2.0, 0.4 / step_size_um))
            smooth_mod = smooth_mod / (np.std(smooth_mod) + 1e-6)
            weights = base_brightness * np.clip(1.0 + along_var * smooth_mod, 0.35, 1.8)
        else:
            weights = np.full(len(curve), base_brightness, dtype=np.float64)

        _splat_trilinear(
            tube_emission_vol,
            curve,
            weights / points_per_xy_pixel,
            voxel_size,
        )

        all_pts_list.append(curve)
        all_tan_list.append(_compute_curve_tangents(curve))
        all_id_list.append(np.full(len(curve), tube_id, dtype=np.uint16))

    fluorescence_3d = fluorescence_3d + tube_emission_vol

    # 4. Build exact 3D ground-truth volumes: clean_zstack, multiplicity_field, tangent_field, instance_mask
    clean_zstack = np.zeros(grid_size, dtype=np.float32)
    multiplicity_field = np.ones(grid_size, dtype=np.float32)
    tangent_field = np.zeros((3, d_dim, h_dim, w_dim), dtype=np.float32)
    instance_mask = np.zeros(grid_size, dtype=np.uint16)

    if n_tubes > 0:
        all_pts = np.concatenate(all_pts_list, axis=0)
        all_tans = np.concatenate(all_tan_list, axis=0)
        all_ids = np.concatenate(all_id_list, axis=0)

        # Restrict KD-tree query to a narrow physical band around the vesicle/curves for speed
        cutoff_um = 3.5 * gt_sigma_um + 0.5 * max(dz, dy, dx)
        min_um = np.maximum(0.0, all_pts.min(axis=0) - cutoff_um)
        max_um = np.minimum(fov_um, all_pts.max(axis=0) + cutoff_um)

        z0 = max(0, int(np.floor(min_um[0] / dz)))
        z1 = min(d_dim, int(np.ceil(max_um[0] / dz)) + 1)
        y0 = max(0, int(np.floor(min_um[1] / dy)))
        y1 = min(h_dim, int(np.ceil(max_um[1] / dy)) + 1)
        x0 = max(0, int(np.floor(min_um[2] / dx)))
        x1 = min(w_dim, int(np.ceil(max_um[2] / dx)) + 1)

        # Further restrict candidate voxels inside ROI using dilated vesicle mask
        sub_mask = ellipsoid_r[z0:z1, y0:y1, x0:x1] <= 1.12
        cand_iz, cand_iy, cand_ix = np.nonzero(sub_mask)

        if cand_iz.size > 0:
            gz = cand_iz + z0
            gy = cand_iy + y0
            gx = cand_ix + x0
            query_um = np.column_stack(
                [
                    (gz + 0.5) * dz,
                    (gy + 0.5) * dy,
                    (gx + 0.5) * dx,
                ]
            )

            # Accumulate per-nanotube Gaussian profiles so overlapping sub-diffraction bundles sum linearly
            sum_heat = np.zeros(len(query_um), dtype=np.float32)
            max_heat = np.zeros(len(query_um), dtype=np.float32)
            for c_pts in curves_um:
                t_i = cKDTree(c_pts)
                d_i, _ = t_i.query(query_um, k=1, distance_upper_bound=cutoff_um)
                v_i = np.isfinite(d_i)
                if np.any(v_i):
                    h_i = np.exp(-0.5 * (d_i[v_i] / gt_sigma_um) ** 2).astype(np.float32)
                    sum_heat[v_i] += h_i
                    max_heat[v_i] = np.maximum(max_heat[v_i], h_i)

            valid = max_heat > 0.0
            if np.any(valid):
                v_gz = gz[valid]
                v_gy = gy[valid]
                v_gx = gx[valid]
                mh = max_heat[valid]
                sh = sum_heat[valid]

                clean_zstack[v_gz, v_gy, v_gx] = mh
                # Profile-invariant local strand multiplicity: 1.0 on single tube, 2.0 on 2-tube bundle, etc.
                mult_vals = np.where(mh >= 0.12, np.clip(sh / np.maximum(mh, 1e-4), 1.0, 8.0), 1.0)
                multiplicity_field[v_gz, v_gy, v_gx] = mult_vals.astype(np.float32)

                # Assign tangent vector & nearest instance ID within core filament radius (heat >= 0.25)
                core_mask = mh >= 0.25
                if np.any(core_mask):
                    c_gz = v_gz[core_mask]
                    c_gy = v_gy[core_mask]
                    c_gx = v_gx[core_mask]
                    c_query = query_um[valid][core_mask]
                    _, c_nidx = cKDTree(all_pts).query(c_query, k=1)
                    tangent_field[:, c_gz, c_gy, c_gx] = all_tans[c_nidx].T
                    instance_mask[c_gz, c_gy, c_gx] = all_ids[c_nidx]

    return SimulatedVesicleGeometry(
        grid_size=grid_size,
        voxel_size_um=voxel_size,
        vesicle_center_um=center_um.astype(np.float32),
        vesicle_radii_um=radii_um.astype(np.float32),
        nanotube_curves_um=curves_um,
        true_lengths_um=true_lengths,
        persistence_lengths_um=lps_um,
        clean_zstack=clean_zstack,
        multiplicity_field=multiplicity_field,
        tangent_field=tangent_field,
        instance_mask=instance_mask,
        vesicle_mask=vesicle_mask,
        fluorescence_3d=fluorescence_3d,
    )
