"""3D skeleton extraction, spur pruning, and tangent/rigidity-guided crossing decoupling."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Sequence

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, zoom
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import skeletonize


def _polyline_length_um(pts_um: np.ndarray) -> float:
    if len(pts_um) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(pts_um, axis=0), axis=1)))


def _build_pruned_voxel_graph(skel_coords: np.ndarray) -> dict[int, set[int]]:
    """Build 26-connected skeleton graph and remove diagonal edges bypassed by closer orthogonal edges."""
    n = len(skel_coords)
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    if n <= 1:
        return adj

    tree = cKDTree(skel_coords.astype(np.float64))
    pairs = tree.query_pairs(r=math.sqrt(3.0) + 1e-3)

    # First collect all 26-neighbor candidate pairs with squared voxel distance in {1, 2, 3}
    raw_adj: dict[int, dict[int, int]] = defaultdict(dict)
    edge_list: list[tuple[int, int, int]] = []
    for u, v in pairs:
        diff = skel_coords[u] - skel_coords[v]
        d2 = int(diff[0] * diff[0] + diff[1] * diff[1] + diff[2] * diff[2])
        raw_adj[u][v] = d2
        raw_adj[v][u] = d2
        edge_list.append((u, v, d2))

    # Keep edge (u, v) iff no common neighbor w has d2(u, w) < d2(u, v) and d2(v, w) < d2(u, v).
    # This eliminates fake 3-clique triangles on L-bends while preserving true crossings.
    for u, v, d2 in edge_list:
        if d2 == 1:
            adj[u].add(v)
            adj[v].add(u)
        else:
            common = set(raw_adj[u].keys()) & set(raw_adj[v].keys())
            bypassed = any(raw_adj[u][w] < d2 and raw_adj[v][w] < d2 for w in common)
            if not bypassed:
                adj[u].add(v)
                adj[v].add(u)
    return adj


def _trace_unbranched_chains(adj: dict[int, set[int]]) -> list[list[int]]:
    """Decompose a voxel graph into maximal unbranched chains of node indices."""
    visited_edges: set[tuple[int, int]] = set()
    chains: list[list[int]] = []

    def mark_edge(a: int, b: int) -> None:
        visited_edges.add((min(a, b), max(a, b)))

    def seen_edge(a: int, b: int) -> bool:
        return (min(a, b), max(a, b)) in visited_edges

    # 1. Trace paths starting from endpoints (deg == 1) and junction nodes (deg >= 3)
    terminals = [u for u, nbrs in adj.items() if len(nbrs) != 2]
    for start in terminals:
        for nxt in adj[start]:
            if seen_edge(start, nxt):
                continue
            chain = [start, nxt]
            mark_edge(start, nxt)
            prev, curr = start, nxt
            while len(adj[curr]) == 2:
                n0, n1 = tuple(adj[curr])
                step = n1 if n0 == prev else n0
                if seen_edge(curr, step):
                    break
                mark_edge(curr, step)
                chain.append(step)
                prev, curr = curr, step
            chains.append(chain)

    # 2. Trace any remaining pure closed loops (all nodes deg == 2)
    for start, nbrs in adj.items():
        if len(nbrs) != 2:
            continue
        for nxt in nbrs:
            if seen_edge(start, nxt):
                continue
            chain = [start, nxt]
            mark_edge(start, nxt)
            prev, curr = start, nxt
            while True:
                n0, n1 = tuple(adj[curr])
                step = n1 if n0 == prev else n0
                if seen_edge(curr, step):
                    break
                mark_edge(curr, step)
                chain.append(step)
                prev, curr = curr, step
                if curr == start:
                    break
            chains.append(chain)

    return chains


def _prune_short_spurs(
    adj: dict[int, set[int]],
    coords_um: np.ndarray,
    spur_min_length_um: float,
    max_iters: int = 3,
) -> dict[int, set[int]]:
    """Iteratively remove short free-end hair spurs attached to junction nodes."""
    for _ in range(max_iters):
        chains = _trace_unbranched_chains(adj)
        removed_any = False
        for ch in chains:
            u0, u1 = ch[0], ch[-1]
            d0, d1 = len(adj[u0]), len(adj[u1])
            is_spur = (d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3)
            if not is_spur:
                continue
            length_um = _polyline_length_um(coords_um[ch])
            if length_um < spur_min_length_um:
                # Delete all nodes along the spur except the junction node
                junc = u1 if d1 >= 3 else u0
                for a, b in zip(ch[:-1], ch[1:]):
                    adj[a].discard(b)
                    adj[b].discard(a)
                for node in ch:
                    if node != junc and len(adj[node]) == 0:
                        pass
                removed_any = True
        if not removed_any:
            break
    return {u: nbrs for u, nbrs in adj.items() if len(nbrs) > 0}


def _estimate_endpoint_outward_tangent(
    chain_pts_um: np.ndarray,
    at_end: int,
    tangent_field: np.ndarray | None,
    voxel_size_um: tuple[float, float, float],
    fit_window_um: float = 2.0,
) -> np.ndarray:
    """Estimate unit tangent pointing OUTWARD from `at_end` (0 for start, -1 for end) of a chain."""
    pts = chain_pts_um if at_end == 0 else chain_pts_um[::-1]
    tip = pts[0]

    # Gather points within `fit_window_um` along the arc, skipping the last ~0.35 um Y-junction bend if long enough
    if len(pts) >= 2:
        dists = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(pts, axis=0), axis=1)])
        total_d = float(dists[-1])
        skip_d = 0.35 if total_d > 1.2 else 0.0
        mask = (dists >= skip_d) & (dists <= max(fit_window_um, dists[min(2, len(dists) - 1)]))
        sub = pts[mask]
        if len(sub) < 2:
            sub = pts[: min(len(pts), 4)]
        vec_geom = sub[0] - sub[-1]
        if len(sub) >= 3:
            centered = sub - sub.mean(axis=0)
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            axis = vh[0]
            if np.dot(axis, vec_geom) < 0:
                axis = -axis
            vec_geom = axis
    else:
        vec_geom = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    norm_g = float(np.linalg.norm(vec_geom))
    vec_geom = vec_geom / norm_g if norm_g > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Optionally blend with network-predicted undirected 3D tangent field (aligned to outward sign)
    if tangent_field is not None:
        dz, dy, dx = voxel_size_um
        _, d_dim, h_dim, w_dim = tangent_field.shape
        # Sample slightly inward from junction center to avoid ambiguous crossing voxel
        probe = pts[min(2, len(pts) - 1)]
        iz = int(np.clip(round(probe[0] / dz - 0.5), 0, d_dim - 1))
        iy = int(np.clip(round(probe[1] / dy - 0.5), 0, h_dim - 1))
        ix = int(np.clip(round(probe[2] / dx - 0.5), 0, w_dim - 1))
        t_net = tangent_field[:, iz, iy, ix].astype(np.float64)
        t_norm = float(np.linalg.norm(t_net))
        if t_norm > 0.25:
            t_net = t_net / t_norm
            if np.dot(t_net, vec_geom) < 0:
                t_net = -t_net
            blended = 0.7 * vec_geom + 0.3 * t_net
            b_norm = float(np.linalg.norm(blended))
            if b_norm > 1e-8:
                vec_geom = blended / b_norm

    return vec_geom


def _stitch_chains_by_rigidity(
    chains_um: list[np.ndarray],
    tangent_field: np.ndarray | None,
    voxel_size_um: tuple[float, float, float],
    max_bridge_dist_um: float = 2.8,
    max_turn_deg: float = 62.0,
) -> list[np.ndarray]:
    """Pair and stitch compatible branch endpoints across junctions and tiny Z-slice gaps.

    Uses Hungarian minimum-cost matching on bending energy + gap distance so two crossing stiff
    nanotubes (A1-X-A2 and B1-X-B2) decouple cleanly into two smooth curves.
    """
    active = [c for c in chains_um if len(c) >= 2]
    if len(active) <= 1:
        return active

    max_turn_rad = math.radians(max_turn_deg)

    # Iteratively match compatible endpoints until no valid continuation pairs remain
    for _ in range(8):
        m = len(active)
        if m <= 1:
            break

        # 2*m endpoints: endpoint (2*i) is start of chain i, (2*i + 1) is end of chain i
        n_ep = 2 * m
        ep_pos = np.zeros((n_ep, 3), dtype=np.float64)
        ep_tan = np.zeros((n_ep, 3), dtype=np.float64)
        for i, ch in enumerate(active):
            ep_pos[2 * i] = ch[0]
            ep_tan[2 * i] = _estimate_endpoint_outward_tangent(ch, 0, tangent_field, voxel_size_um)
            ep_pos[2 * i + 1] = ch[-1]
            ep_tan[2 * i + 1] = _estimate_endpoint_outward_tangent(ch, -1, tangent_field, voxel_size_um)

        inf_cost = 1e6
        cost = np.full((n_ep, n_ep), inf_cost, dtype=np.float64)

        for a in range(n_ep):
            chain_a = a // 2
            for b in range(a + 1, n_ep):
                chain_b = b // 2
                if chain_a == chain_b:
                    continue
                gap_vec = ep_pos[b] - ep_pos[a]
                dist = float(np.linalg.norm(gap_vec))
                if dist > max_bridge_dist_um:
                    continue

                # Smooth continuation requires outward tangents to point toward each other: u_a . u_b ~ -1
                cos_opp = float(np.clip(-np.dot(ep_tan[a], ep_tan[b]), -1.0, 1.0))
                turn_angle = math.acos(cos_opp)
                if turn_angle > max_turn_rad:
                    continue

                # Disallow backwards overshoots and parallel sideways jumps using anisotropic lateral offset
                # (Z has 1.0 um voxel spacing vs 0.158 um in XY, so weight Z lateral deviation by 0.5x)
                lateral_penalty = 0.0
                if dist > 1e-4:
                    proj_a = float(np.dot(gap_vec, ep_tan[a]))
                    proj_b = float(np.dot(-gap_vec, ep_tan[b]))
                    if dist > 0.80 and (proj_a < -0.15 * dist or proj_b < -0.15 * dist):
                        continue
                    lat_vec_a = gap_vec - proj_a * ep_tan[a]
                    lat_vec_b = -gap_vec - proj_b * ep_tan[b]
                    scale_aniso = np.array([0.5, 1.0, 1.0], dtype=np.float64)
                    perp_a = float(np.linalg.norm(lat_vec_a * scale_aniso))
                    perp_b = float(np.linalg.norm(lat_vec_b * scale_aniso))
                    perp_mean = 0.5 * (perp_a + perp_b)
                    max_lat = 0.75 + 0.15 * dist
                    if perp_mean > max_lat:
                        continue
                    lateral_penalty = perp_mean / max_lat

                pair_cost = (turn_angle / max_turn_rad) ** 2 + 0.35 * (dist / max_bridge_dist_um) ** 2 + 0.4 * lateral_penalty
                cost[a, b] = pair_cost
                cost[b, a] = pair_cost

        # Augment cost matrix with self-unmatched option (cost = 1.8) so bad pairs aren't forced
        unmatched_cost = 1.8
        aug = np.full((n_ep, n_ep), inf_cost, dtype=np.float64)
        np.fill_diagonal(aug, unmatched_cost)
        mask_valid = cost < inf_cost
        aug[mask_valid] = cost[mask_valid]

        row_ind, col_ind = linear_sum_assignment(aug)
        accepted_pairs: list[tuple[int, int]] = []
        used_ep: set[int] = set()
        for r, c in zip(row_ind, col_ind):
            if r < c and aug[r, c] < unmatched_cost and r not in used_ep and c not in used_ep:
                accepted_pairs.append((r, c))
                used_ep.add(r)
                used_ep.add(c)

        if not accepted_pairs:
            break

        # Stitch accepted endpoint pairs along connected components of chains
        ep_partner: dict[int, int] = {}
        for a, b in accepted_pairs:
            ep_partner[a] = b
            ep_partner[b] = a

        visited_chains: set[int] = set()
        new_chains: list[np.ndarray] = []

        # Helper to orient chain `ci` when entering at endpoint `enter_ep` (0 or 1) -> exits at `1 - enter_ep`
        def oriented_points(ci: int, enter_side: int) -> np.ndarray:
            return active[ci] if enter_side == 0 else active[ci][::-1]

        # First start from chains that have at least one free (unpaired) endpoint
        start_candidates: list[tuple[int, int]] = []
        for ci in range(m):
            p0_has = (2 * ci) in ep_partner
            p1_has = (2 * ci + 1) in ep_partner
            if not p0_has:
                start_candidates.append((ci, 0))
            elif not p1_has:
                start_candidates.append((ci, 1))

        for start_ci, start_side in start_candidates:
            if start_ci in visited_chains:
                continue
            visited_chains.add(start_ci)
            pieces = [oriented_points(start_ci, start_side)]
            exit_ep = 2 * start_ci + (1 - start_side)

            while exit_ep in ep_partner:
                nxt_ep = ep_partner[exit_ep]
                nxt_ci = nxt_ep // 2
                nxt_side = nxt_ep % 2
                if nxt_ci in visited_chains:
                    break
                visited_chains.add(nxt_ci)
                nxt_pts = oriented_points(nxt_ci, nxt_side)
                if np.linalg.norm(pieces[-1][-1] - nxt_pts[0]) < 1e-5:
                    pieces.append(nxt_pts[1:])
                else:
                    pieces.append(nxt_pts)
                exit_ep = 2 * nxt_ci + (1 - nxt_side)

            new_chains.append(np.concatenate(pieces, axis=0))

        # Any remaining cyclic components
        for start_ci in range(m):
            if start_ci in visited_chains:
                continue
            visited_chains.add(start_ci)
            pieces = [active[start_ci]]
            exit_ep = 2 * start_ci + 1
            while exit_ep in ep_partner:
                nxt_ep = ep_partner[exit_ep]
                nxt_ci = nxt_ep // 2
                nxt_side = nxt_ep % 2
                if nxt_ci in visited_chains:
                    break
                visited_chains.add(nxt_ci)
                nxt_pts = oriented_points(nxt_ci, nxt_side)
                if np.linalg.norm(pieces[-1][-1] - nxt_pts[0]) < 1e-5:
                    pieces.append(nxt_pts[1:])
                else:
                    pieces.append(nxt_pts)
                exit_ep = 2 * nxt_ci + (1 - nxt_side)
            new_chains.append(np.concatenate(pieces, axis=0))

        active = new_chains

    return active


def extract_decoupled_3d_polylines(
    centerline_vol: np.ndarray,
    voxel_size_um: Sequence[float] = (1.0, 0.158, 0.158),
    tangent_field: np.ndarray | None = None,
    vesicle_mask: np.ndarray | None = None,
    low_threshold: float = 0.14,
    high_threshold: float = 0.30,
    spur_min_length_um: float = 0.95,
    max_bridge_dist_um: float = 2.8,
    max_turn_deg: float = 62.0,
) -> list[np.ndarray]:
    """Extract decoupled 3D nanotube polylines (in physical ZYX micrometers) from a 3D heatmap.

    Steps:
      1. Optional vesicle mask gating + mild sub-voxel smoothing
      2. Quasi-isotropic Z-upsampling so inclined tubes don't stair-step across 1.0 um Z slices
      3. Hysteresis thresholding + 3D morphological skeletonization
      4. Gabriel-pruned 26-connected voxel graph + short spur removal
      5. Sub-voxel local intensity centroid refinement
      6. Rigidity- and tangent-guided junction decoupling & gap stitching
    """
    dz, dy, dx = float(voxel_size_um[0]), float(voxel_size_um[1]), float(voxel_size_um[2])
    vol = np.asarray(centerline_vol, dtype=np.float32)

    if vesicle_mask is not None:
        vmask = binary_dilation(np.asarray(vesicle_mask) > 0.25, iterations=2)
        vol = vol * vmask.astype(np.float32)

    if float(vol.max()) < high_threshold:
        return []

    # Tight 3D bounding-box crop around candidate foreground for 8-10x faster zoom & skeletonize
    cand_zyx = np.argwhere(vol >= max(0.03, 0.4 * low_threshold))
    if len(cand_zyx) == 0:
        return []
    pad = 3
    z_min, y_min, x_min = np.maximum(0, cand_zyx.min(axis=0) - pad)
    z_max, y_max, x_max = np.minimum(vol.shape, cand_zyx.max(axis=0) + pad + 1)
    vol_crop = vol[z_min:z_max, y_min:y_max, x_min:x_max]

    # Upsample Z so effective axial voxel spacing approaches ~0.25 um (quasi-isotropic with XY=0.158 um)
    z_up = max(1, int(round(dz / max(min(dy, dx) * 1.6, 0.15))))
    if z_up > 1:
        vol_iso = zoom(vol_crop, zoom=(z_up, 1, 1), order=1)
    else:
        vol_iso = vol_crop.copy()
    dz_iso = dz / z_up

    # Very light smoothing suppresses single-pixel surface bumps that cause spurious hair spurs
    vol_smooth = gaussian_filter(vol_iso, sigma=(0.5, 0.6, 0.6))
    binary = apply_hysteresis_threshold(vol_smooth, low=low_threshold, high=high_threshold)
    if not np.any(binary):
        return []

    skel = skeletonize(binary)
    skel_zyx = np.argwhere(skel)
    if len(skel_zyx) < 2:
        return []

    # Sub-voxel intensity-centroid shift within +-1 voxel in (Z_iso, Y, X) for smoother Z coordinates
    d_i, h_i, w_i = vol_smooth.shape
    z_off_um = z_min * dz
    y_off_um = y_min * dy
    x_off_um = x_min * dx
    refined_um = np.empty((len(skel_zyx), 3), dtype=np.float64)
    for idx, (iz, iy, ix) in enumerate(skel_zyx):
        z0, z1 = max(0, iz - 1), min(d_i, iz + 2)
        y0, y1 = max(0, iy - 1), min(h_i, iy + 2)
        x0, x1 = max(0, ix - 1), min(w_i, ix + 2)
        patch = np.maximum(vol_smooth[z0:z1, y0:y1, x0:x1] - 0.5 * low_threshold, 0.0) ** 2
        w_sum = float(patch.sum())
        if w_sum > 1e-8:
            zz, yy, xx = np.meshgrid(
                np.arange(z0, z1, dtype=np.float64),
                np.arange(y0, y1, dtype=np.float64),
                np.arange(x0, x1, dtype=np.float64),
                indexing="ij",
            )
            cz = float((patch * zz).sum() / w_sum)
            cy = float((patch * yy).sum() / w_sum)
            cx = float((patch * xx).sum() / w_sum)
        else:
            cz, cy, cx = float(iz), float(iy), float(ix)
        refined_um[idx, 0] = z_off_um + (cz + 0.5) * dz_iso
        refined_um[idx, 1] = y_off_um + (cy + 0.5) * dy
        refined_um[idx, 2] = x_off_um + (cx + 0.5) * dx

    adj = _build_pruned_voxel_graph(skel_zyx)
    adj = _prune_short_spurs(adj, refined_um, spur_min_length_um=spur_min_length_um)
    raw_index_chains = _trace_unbranched_chains(adj)
    chains_um = [refined_um[ch] for ch in raw_index_chains if len(ch) >= 2]

    stitched_um = _stitch_chains_by_rigidity(
        chains_um=chains_um,
        tangent_field=tangent_field,
        voxel_size_um=(dz, dy, dx),
        max_bridge_dist_um=max_bridge_dist_um,
        max_turn_deg=max_turn_deg,
    )
    return stitched_um
