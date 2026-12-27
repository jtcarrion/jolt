"""Build 3D particle hypotheses from 2D picks by Sinkhorn matching of tilt pairs (the original JOLT "tracklet" init).

A port of the initialization in the original ``particle_picker`` pipeline (``sinkhorn_matching.py``), as run
for the CZI DS-10441 benchmark arm ``mergefix_topaz_q25_r5`` (``--search_radius 10 --short_tilts 7
--off_axis_tilt_centers 6,-6,-12,12 --off_axis_merge_radius_3d 5 --residual_threshold 12 --length_thresh 3``,
``--disjoint_policy drop``, no EM expansion), with the optional cosine stretch (``--use_cosine_stretch``) and the robust
triangulation of trajectories without a near-zero view (``--pre_ba_em_expand``) of its other recipes. Three deliberate
differences from the original: the search region is a circle (it was an ellipse), only reciprocal matches are used
(``--clean_match_graph``, off by default there), and every tilt within 30 degrees of 0 is a window center (it was 6, -6,
-12, 12). Stages:

1. **Pairwise matching.** Every ordered pair of tilts within ``+-short_tilts`` of 0 is matched with an entropic
   (Sinkhorn) assignment with a dustbin row and column. The cost is the squared distance in units of the search
   radius, ``max(d)^2 + 10`` outside the radius, and 2.25 for the dustbin. With ``cosine_stretch`` the picks are first
   moved to where a particle at z = 0 appears in the other tilt.
2. **Match graph.** For each pick, the argmax of its row (and column) in each pair, dustbin included. A match is kept
   only if it is reciprocal: each of the two picks is the other's best match.
3. **Trajectories.** Picks on the flattest tilt with at least ``min_seed_matches`` matches seed a trajectory of their
   direct matches (one pick per tilt, each pick used once). A second pass seeds on the non-zero tilts, nearest to 0
   first, and keeps the trajectories without a near-zero view.
4. **Off-axis passes.** Steps 1-3 (first pass only, seeded at the tilt nearest the center) in windows of
   ``+-short_tilts`` around each of ``off_axis_centers`` (default: every other tilt within ``max_center`` of 0).
5. **Merge.** Every candidate is triangulated alone and dropped if its residual exceeds ``residual_threshold``.
   Candidates whose 3D points lie within ``merge_radius_3d`` are merged (same-tilt conflicts go to the trajectory
   with the lowest residual) and kept if the merge fits. Finally each pick is kept by one trajectory only (the best
   fitting); a trajectory that lost picks is re-triangulated and dropped if it no longer fits.
6. **Triangulation.** Trajectories with at least ``min_length`` tilts are triangulated by a robust (Huber IRLS) solve,
   anchored to the view within ``zero_tilt_tol_deg`` of 0 if there is one.

The picks passed in must already be in the aligned frame. Points are returned in JOLT's centered 3D frame.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.spatial import cKDTree

#: Projection of the original's tomogram-bounds check used when judging a single trajectory: margin x, y, z (px).
EVALUATION_MARGIN_XYZ = (10.0, 10.0, 5.0)
#: Search radius (px): ``joint_optimize --search_radius`` (the original CZI benchmark recipe used 10).
DEFAULT_SEARCH_RADIUS_PX = 12.0


@dataclass
class SinkhornSettings:
    """Parameters of the Sinkhorn initialization (see the module docstring for the differences from the original)."""

    search_radius_px: float = DEFAULT_SEARCH_RADIUS_PX
    short_tilts_deg: float = 7.0  # half-width of the central window and of every off-axis window
    off_axis_centers_deg: tuple[float, ...] | None = None  # None: every tilt within max_center_deg of 0
    max_center_deg: float = 30.0
    cosine_stretch: bool = False  # correct x for the tilt difference (at z = 0) before matching two tilts
    merge_radius_3d_px: float = 5.0
    residual_threshold_px: float = 12.0
    min_length: int = 3  # tilts per trajectory for the final triangulation
    min_seed_matches: int = 3
    seed_min_prob: float = 0.05
    link_min_prob: float = 0.05
    affinity_temperature: float = 1.0
    max_iterations: int = 1000
    convergence_delta: float = 0.01
    check_interval: int = 25
    reciprocal: bool = True  # keep only matches where each pick is the other's best match
    window_tol_deg: float = 0.11
    zero_tilt_tol_deg: float = 0.5
    weight_decay_per_deg: float = 0.1
    huber_delta: float = 1.0
    outlier_sigma: float = 2.0
    min_inlier_views: int = 2
    max_irls_iter: int = 10


@dataclass
class SinkhornResult:
    """Triangulated 3D points and the picks of each one."""

    X_3d: np.ndarray  # (N, 3) centered 3D points
    trajectories: list[set[int]]  # global pick ids (index into node_mapping) per point
    node_mapping: list[tuple[float, int]]
    stage_counts: dict[str, int] = field(default_factory=dict)


def window_centers(tilts, s: SinkhornSettings) -> tuple[float, ...]:
    """Centers of the off-axis windows: the given ones, or every tilt within ``max_center_deg`` of 0.

    The flattest tilt is left out of the default because the central window already seeds on it.
    """
    if s.off_axis_centers_deg is not None:
        return tuple(s.off_axis_centers_deg)
    tilts = sorted(float(t) for t in tilts)
    flattest = min(tilts, key=abs, default=None)
    return tuple(t for t in tilts if abs(t) <= s.max_center_deg + s.window_tol_deg and t != flattest)


# ----------------------------------------------------------------------------------------------------------------
# 1. Pairwise matching
# ----------------------------------------------------------------------------------------------------------------


def sinkhorn_normalization(
    matrix, max_iterations=1000, epsilon=1e-6, convergence_delta=None, check_interval=100, stagnation_tol=1e-6
):
    """Scale an ``(m + 1, n + 1)`` affinity matrix (last row and column: dustbin) towards fixed marginals.

    Rows target ``n / m`` and columns 1 when ``m > n``, else rows 1 and columns ``m / n``, dustbin included. These are
    inconsistent when ``m != n``, so the iteration stops at its fixed point (stagnation test), as in the original.
    """
    m_with_dustbin, n_with_dustbin = matrix.shape
    m, n = m_with_dustbin - 1, n_with_dustbin - 1
    if m > n:
        row_sum, col_sum = n / m, 1.0
    else:
        row_sum, col_sum = 1.0, m / n
    matrix = matrix + epsilon
    u = torch.ones(m_with_dustbin, device=matrix.device)
    v = torch.ones(n_with_dustbin, device=matrix.device)
    clamp = 1e12
    check_interval = max(1, int(check_interval))
    previous = (None, None)
    stagnant = 0
    for it in range(max_iterations):
        row_sums = (matrix * v.unsqueeze(0)).sum(dim=1)
        u = torch.clamp(row_sum / row_sums, min=1.0 / clamp, max=clamp)
        col_sums = (matrix * u.unsqueeze(1)).sum(dim=0)
        v = torch.clamp(col_sum / col_sums, min=1.0 / clamp, max=clamp)
        if (it + 1) % check_interval == 0:
            scaled = matrix * u.unsqueeze(1) * v.unsqueeze(0)
            row_sums = scaled.sum(dim=1)
            col_sums = scaled.sum(dim=0)
            row_diff = torch.max(torch.abs(row_sums[:-1] - row_sum))
            col_diff = torch.max(torch.abs(col_sums[:-1] - col_sum))
            if max(row_diff, col_diff) < epsilon:
                break
            if convergence_delta is not None:
                row_diff_all = torch.max(torch.abs(row_sums - row_sum))
                col_diff_all = torch.max(torch.abs(col_sums - col_sum))
                if max(row_diff_all, col_diff_all) < float(convergence_delta):
                    break
            if stagnation_tol is not None and previous[0] is not None:
                dr = torch.max(torch.abs(row_sums - previous[0]))
                dc = torch.max(torch.abs(col_sums - previous[1]))
                if max(float(dr), float(dc)) < float(stagnation_tol):
                    stagnant += 1
                    if stagnant >= 3:
                        break
                else:
                    stagnant = 0
            previous = (row_sums.clone(), col_sums.clone())
    normalized = matrix * u.unsqueeze(1) * v.unsqueeze(0)
    if not torch.isfinite(normalized).all():  # degenerate input: all mass to the dustbin
        normalized = torch.zeros_like(matrix)
        normalized[:-1, -1] = row_sum
        normalized[-1, :-1] = col_sum
        normalized[-1, -1] = min(row_sum, col_sum)
    return normalized


def cosine_stretch(xy: torch.Tensor, tilt1: float, tilt2: float, image_width: int) -> torch.Tensor:
    """Move ``(n, 2)`` corner-frame picks of tilt1 to tilt2 for particles at z = 0: ``x`` scales about the tilt axis."""
    center = (image_width - 1) / 2.0
    cos1, cos2 = np.cos(np.radians(tilt1)), np.cos(np.radians(tilt2))
    mapped = xy.clone()
    mapped[:, 0] = (xy[:, 0] - center) * float(cos2 / cos1 if abs(cos1) > 1e-6 else 1.0) + center
    return mapped


def match_tilt_pairs(
    coords_by_tilt: dict, s: SinkhornSettings, device: torch.device, image_width: int | None = None
) -> dict:
    """Soft assignment matrices ``{(tilt1, tilt2): (m + 1, n + 1) CPU tensor}`` for every ordered pair of tilts.

    ``image_width`` (aligned tilt image, pixels) is needed with ``cosine_stretch``.
    """
    if s.cosine_stretch and image_width is None:
        raise ValueError("cosine_stretch needs the image width")
    soft_assignments = {}
    dustbin_cost = None
    for tilt1, particles1 in coords_by_tilt.items():
        for tilt2, particles2 in coords_by_tilt.items():
            if tilt1 == tilt2:
                continue
            p1 = torch.as_tensor(particles1, dtype=torch.float32)
            p2 = torch.as_tensor(particles2, dtype=torch.float32)
            mapped = p1[:, :2]
            if s.cosine_stretch:
                mapped = cosine_stretch(mapped, tilt1, tilt2, image_width)
            mapped = mapped.to(device=device, dtype=torch.float32)
            p2_xy = p2[:, :2].to(device=device, dtype=torch.float32)
            dx = mapped[:, 0:1] - p2_xy[None, :, 0]
            dy = mapped[:, 1:2] - p2_xy[None, :, 1]
            dists = torch.sqrt(dx**2 + dy**2) / s.search_radius_px  # in units of the search radius
            m, n = dists.shape
            d2 = dists**2
            if dustbin_cost is None:
                dustbin_cost = (1.5 * 1.0 / 1.0) ** 2
            large_value = float(dists.max() ** 2) + 10.0
            cost = torch.full((m + 1, n + 1), large_value, dtype=torch.float32, device=dists.device)
            cost[:m, :n] = torch.where(dists <= 1.0, d2, large_value)
            cost[:m, -1] = dustbin_cost
            cost[-1, :n] = dustbin_cost
            cost[-1, -1] = large_value
            affinity = torch.exp(-cost / s.affinity_temperature)
            p = sinkhorn_normalization(
                affinity,
                max_iterations=s.max_iterations,
                convergence_delta=s.convergence_delta,
                check_interval=s.check_interval,
            )
            soft_assignments[(tilt1, tilt2)] = p.detach().cpu()
    return soft_assignments


# ----------------------------------------------------------------------------------------------------------------
# 2. Match graph
# ----------------------------------------------------------------------------------------------------------------


def build_node_mapping(coords_by_tilt: dict) -> list[tuple[float, int]]:
    """Global pick id -> ``(tilt, local index)``, tilts in ascending order."""
    return [(tilt, i) for tilt in sorted(coords_by_tilt) for i in range(len(coords_by_tilt[tilt]))]


def track_top_matches(soft_assignments: dict, node_mapping, device: torch.device) -> dict:
    """``{gid: {tilt: (match gid or -1, local column, is_dustbin, prob)}}`` from the argmax of every row and column.

    The pass over ``(t1, t2)`` writes columns into ``tracking[g2][t1]`` and the later pass over ``(t2, t1)`` rows
    overwrites the same entry, as in the original (the order of ``soft_assignments`` matters).
    """
    tracking = {}
    tilt_to_indices = {}
    for gid, (tilt, _local) in enumerate(node_mapping):
        tilt_to_indices.setdefault(tilt, []).append(gid)
        tracking[gid] = {}
    for (tilt1, tilt2), p in soft_assignments.items():
        if p is None or p.numel() == 0:
            continue
        p = p.to(device)
        indices1 = tilt_to_indices.get(tilt1, [])
        indices2 = tilt_to_indices.get(tilt2, [])
        if indices1:
            rows = min(len(indices1), p.shape[0] - 1)
            if rows > 0:
                probs = p[:rows, :]
                top = torch.argmax(probs, dim=1)
                top_prob = probs[torch.arange(rows), top]
                dustbin = top == (probs.shape[1] - 1)
                for i in range(rows):
                    j = int(top[i].item())
                    match = indices2[j] if j < len(indices2) else -1
                    tracking[indices1[i]][tilt2] = (match, j, bool(dustbin[i].item()), float(top_prob[i].item()))
        if indices2:
            cols = min(len(indices2), p.shape[1] - 1)
            if cols > 0:
                probs = p[:, :cols]
                top = torch.argmax(probs, dim=0)
                top_prob = probs[top, torch.arange(cols)]
                dustbin = top == (probs.shape[0] - 1)
                for i in range(cols):
                    j = int(top[i].item())
                    match = indices1[j] if j < len(indices1) else -1
                    tracking[indices2[i]][tilt1] = (match, j, bool(dustbin[i].item()), float(top_prob[i].item()))
    return tracking


def keep_reciprocal(tracking: dict, node_mapping) -> tuple[dict, int, int]:
    """Turn every match that is not reciprocal into a dustbin match; return the new graph, matches kept and removed."""
    cleaned, kept, removed = {}, 0, 0
    for gid, matches in tracking.items():
        tilt = node_mapping[gid][0]
        cleaned[gid] = {}
        for other_tilt, entry in matches.items():
            match, local, is_dustbin, prob = entry
            if not is_dustbin and match != -1:
                back = tracking.get(match, {}).get(tilt)
                if back is not None and not back[2] and back[0] == gid:
                    kept += 1
                else:
                    removed += 1
                    entry = (-1, local, True, prob)
            cleaned[gid][other_tilt] = entry
    return cleaned, kept, removed


def track_stats(tracking: dict) -> dict:
    """Per pick: number of non-dustbin matches and the sum of their probabilities."""
    stats = {}
    for gid, matches in tracking.items():
        count, prob = 0, 0.0
        for _match, _local, is_dustbin, p in matches.values():
            if not is_dustbin:
                count += 1
                prob += p
        stats[gid] = (count, prob)
    return stats


# ----------------------------------------------------------------------------------------------------------------
# 3. Trajectories
# ----------------------------------------------------------------------------------------------------------------


def _grow(seed: int, tracking: dict, gid_tilt: dict, used: set, s: SinkhornSettings) -> set:
    """Return the seed and its direct matches: not dustbin, probability >= link_min_prob, one pick per tilt, unused."""
    trajectory = {seed}
    used.add(seed)
    tilts = {gid_tilt[seed]}
    for match, _local, is_dustbin, prob in tracking.get(seed, {}).values():
        if match in used or is_dustbin or prob < s.link_min_prob or match == -1:
            continue
        match_tilt = gid_tilt.get(match)
        if match_tilt is not None and any(abs(t - match_tilt) < 0.1 for t in tilts):
            continue
        trajectory.add(match)
        used.add(match)
        if match_tilt is not None:
            tilts.add(match_tilt)
    return trajectory


def _seeds(stats: dict, candidates, s: SinkhornSettings, used=None) -> list[int]:
    """Candidate picks with enough confident matches, best first (count x mean probability; stable)."""
    seeds = []
    for gid in candidates:
        if used is not None and gid in used:
            continue
        count, prob = stats.get(gid, (0, 0.0))
        if count <= 0:
            continue
        mean = prob / count
        if count >= s.min_seed_matches and mean >= s.seed_min_prob:
            seeds.append((gid, count * mean))
    seeds.sort(key=lambda x: x[1], reverse=True)
    return [gid for gid, _score in seeds]


def extract_trajectories(tracking, stats, node_mapping, coords_by_tilt, s: SinkhornSettings, seed_tilt=None):
    """Trajectories seeded on one tilt: the flattest, or the one nearest ``seed_tilt``."""
    tilts = list(coords_by_tilt)
    if not tilts:
        return []
    if seed_tilt is None:
        anchor = min(tilts, key=lambda t: abs(t))
    else:
        anchor = min(tilts, key=lambda t: abs(float(t) - float(seed_tilt)))
    gid_tilt = {gid: tilt for gid, (tilt, _local) in enumerate(node_mapping)}
    on_anchor = [gid for gid, (tilt, _local) in enumerate(node_mapping) if abs(float(tilt) - float(anchor)) < 0.1]
    trajectories, used = [], set()
    for seed in _seeds(stats, on_anchor, s):
        if seed in used:
            continue
        trajectory = _grow(seed, tracking, gid_tilt, used, s)
        if len(trajectory) > 1:
            trajectories.append(trajectory)
    return trajectories


def extract_nonzero_trajectories(tracking, stats, node_mapping, s: SinkhornSettings, used: set):
    """Trajectories seeded on the non-zero tilts, by increasing |tilt| (+ before -), skipping picks in ``used``."""
    gid_tilt = {gid: float(tilt) for gid, (tilt, _local) in enumerate(node_mapping)}
    all_tilts = sorted({float(t) for t, _ in node_mapping})
    nonzero = [t for t in all_tilts if abs(t) > s.zero_tilt_tol_deg]
    order = []
    for level in sorted({abs(t) for t in nonzero}):
        plus = [t for t in nonzero if t > 0 and abs(abs(t) - level) < 1e-6]
        minus = [t for t in nonzero if t < 0 and abs(abs(t) - level) < 1e-6]
        order += plus[:1] + minus[:1]
    trajectories, used = [], set(used)
    for anchor in order:
        on_anchor = [gid for gid in range(len(node_mapping)) if abs(gid_tilt[gid] - anchor) < 0.1]
        for seed in _seeds(stats, on_anchor, s, used=used):
            if seed in used:
                continue
            trajectory = _grow(seed, tracking, gid_tilt, used, s)
            if len(trajectory) > 1:
                trajectories.append(trajectory)
    return trajectories


def has_zero_view(trajectory, node_mapping, tol_deg: float) -> bool:
    """Whether the trajectory has a pick on a tilt within ``tol_deg`` of 0."""
    return any(abs(float(node_mapping[gid][0])) <= tol_deg for gid in trajectory)


def _window_trajectories(
    coords_window: dict, s: SinkhornSettings, device, image_width: int, counts: dict, seed_tilt=None
):
    """Run steps 1-3 on one tilt window; return its trajectories (window ids) and the window's node mapping."""
    soft = match_tilt_pairs(coords_window, s, device, image_width)
    node_mapping = build_node_mapping(coords_window)
    tracking = track_top_matches(soft, node_mapping, device)
    if s.reciprocal:
        tracking, kept, removed = keep_reciprocal(tracking, node_mapping)
        counts["matches_reciprocal"] = counts.get("matches_reciprocal", 0) + kept
        counts["matches_not_reciprocal"] = counts.get("matches_not_reciprocal", 0) + removed
    stats = track_stats(tracking)
    return (
        extract_trajectories(tracking, stats, node_mapping, coords_window, s, seed_tilt),
        node_mapping,
        (
            tracking,
            stats,
        ),
    )


# ----------------------------------------------------------------------------------------------------------------
# 5-6. Triangulation and merge
# ----------------------------------------------------------------------------------------------------------------


def _observation_matrix(trajectories, node_mapping, coords_by_tilt, all_tilts, image_hw):
    """``(N, 2M)`` float32 centered ``u, v`` per trajectory and tilt (NaN where missing), y up."""
    height, width = image_hw
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    column = {tilt: i for i, tilt in enumerate(all_tilts)}
    xy = np.full((len(trajectories), 2 * len(all_tilts)), np.nan, dtype=np.float32)
    for k, trajectory in enumerate(trajectories):
        for gid in trajectory:
            tilt, local = node_mapping[gid]
            if tilt not in column or tilt not in coords_by_tilt or local >= len(coords_by_tilt[tilt]):
                continue
            x, y = coords_by_tilt[tilt][local][:2]
            y = (height - 1) - float(y)
            xy[k, 2 * column[tilt]] = float(x) - cx
            xy[k, 2 * column[tilt] + 1] = y - cy
    return xy


def _keep_unique_tilt_trajectories(trajectories, node_mapping, min_length):
    """Apply the original's length filter: unique tilts if a trajectory holds two picks of a tilt, else size."""
    unique = [len({node_mapping[g][0] for g in t}) for t in trajectories]
    if any(len(t) != u for t, u in zip(trajectories, unique, strict=True)):
        return [t for t, u in zip(trajectories, unique, strict=True) if u >= min_length]
    return [t for t in trajectories if len(t) >= min_length]


def triangulate_least_squares(xy: np.ndarray, angles_deg: np.ndarray, weight_decay_per_deg: float):
    """Weighted least squares per row: ``y`` = weighted mean of ``v``; ``(x, z)`` from ``u = cos x + sin z``.

    Weights ``exp(-decay |angle|)``. Returns ``(N, 3)`` points (NaN without views) and per-point RMSE (per
    coordinate, over the views used).
    """
    xy = np.asarray(xy, dtype=float)
    n, m = xy.shape[0], xy.shape[1] // 2
    angles_deg = np.asarray(angles_deg, dtype=float).reshape(-1)
    angles = np.deg2rad(angles_deg)
    weights = np.exp(-weight_decay_per_deg * np.abs(angles_deg))
    points = np.full((n, 3), np.nan, dtype=float)
    for i in range(n):
        views = [v for v in range(m) if np.isfinite(xy[i, 2 * v]) and np.isfinite(xy[i, 2 * v + 1])]
        if not views:
            continue
        v_idx = np.array(views, dtype=int)
        w = weights[v_idx]
        y_vals = xy[i, 2 * v_idx + 1]
        y_i = np.sum(w * y_vals) / np.sum(w) if np.sum(w) > 0 else np.mean(y_vals)
        design = np.column_stack([np.cos(angles[v_idx]), np.sin(angles[v_idx])]) * np.sqrt(w)[:, None]
        try:
            (x_i, z_i), *_ = np.linalg.lstsq(design, xy[i, 2 * v_idx] * np.sqrt(w), rcond=None)
        except Exception:
            continue
        points[i] = (x_i, y_i, z_i)
    return points, _rmse_per_point(xy, angles, points)


def _rmse_per_point(xy, angles, points):
    n, m = xy.shape[0], xy.shape[1] // 2
    sq, count = np.zeros(n), np.zeros(n, dtype=int)
    for v in range(m):
        c, s_ = np.cos(angles[v]), np.sin(angles[v])
        proj = np.column_stack([c * points[:, 0] + s_ * points[:, 2], points[:, 1]])
        meas = xy[:, 2 * v : 2 * v + 2]
        valid = np.isfinite(meas).all(axis=1) & np.isfinite(points).all(axis=1)
        if np.any(valid):
            sq[valid] += np.sum((proj[valid] - meas[valid]) ** 2, axis=1)
            count[valid] += 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.sqrt(np.where(count > 0, sq / count, 0.0))


def triangulate_robust(xy: np.ndarray, angles_deg: np.ndarray, s: SinkhornSettings) -> np.ndarray:
    """Robust triangulation (the original ``reconstruct_y_axis_with_zero_anchor_robust``).

    With the flattest tilt (within ``zero_tilt_tol_deg``) among the views: ``y`` from that view and ``(x, z)`` on
    the line that reproduces its ``u`` exactly, the position along the line from the other views by Huber IRLS plus
    an inlier re-solve. Without it: ``(x, z)`` and ``y`` each by Huber IRLS. Returns ``(N, 3)`` (NaN if unsolved).
    """
    xy = np.asarray(xy, dtype=float)
    n, m = xy.shape[0], xy.shape[1] // 2
    angles_deg = np.asarray(angles_deg, dtype=float).reshape(-1)
    angles = np.deg2rad(angles_deg)
    cos_t, sin_t = np.cos(angles), np.sin(angles)
    w_angle = np.exp(-s.weight_decay_per_deg * np.abs(angles_deg))
    zero = int(np.argmin(np.abs(angles_deg)))
    points = np.full((n, 3), np.nan, dtype=float)
    for i in range(n):
        views = [v for v in range(m) if np.isfinite(xy[i, 2 * v]) and np.isfinite(xy[i, 2 * v + 1])]
        if not views:
            continue
        if zero in views and abs(angles_deg[zero]) <= s.zero_tilt_tol_deg:
            u0, y_i = xy[i, 2 * zero], xy[i, 2 * zero + 1]
            anchor = np.array([cos_t[zero], sin_t[zero]]) * float(u0)
            null = np.array([-sin_t[zero], cos_t[zero]])
            others = [v for v in views if v != zero]
            if not others:
                continue
            design = np.array([np.dot(np.array([cos_t[v], sin_t[v]]), null) for v in others]).reshape(-1, 1)
            target = np.array([xy[i, 2 * v] - np.dot(np.array([cos_t[v], sin_t[v]]), anchor) for v in others])
            lam = _robust_irls(design, target, w_angle[others], s)
            if not np.isfinite(lam).all():
                continue
            x_i, z_i = anchor + null * float(lam[0])
        else:
            design = np.column_stack([cos_t[views], sin_t[views]])
            xz = _robust_irls(design, np.array([xy[i, 2 * v] for v in views]), w_angle[views], s)
            if not np.isfinite(xz).all():
                continue
            x_i, z_i = float(xz[0]), float(xz[1])
            y = _robust_irls(np.ones((len(views), 1)), np.array([xy[i, 2 * v + 1] for v in views]), w_angle[views], s)
            if not np.isfinite(y).all():
                continue
            y_i = float(y[0])
        points[i] = (x_i, y_i, z_i)
    return points


def _robust_scale(abs_residuals):
    abs_residuals = np.asarray(abs_residuals, dtype=float)
    if abs_residuals.size == 0:
        return np.nan
    med = float(np.median(abs_residuals))
    scale = med / 0.6745 if med > 0 else float(np.std(abs_residuals))
    return scale if np.isfinite(scale) and scale > 0 else np.nan


def _weighted_solve(design, target, weights):
    design, target, weights = (np.asarray(a, dtype=float) for a in (design, target, weights))
    target, weights = target.reshape(-1), weights.reshape(-1)
    k = int(design.shape[1])
    if design.shape[0] < k or target.size != design.shape[0]:
        return np.full(k, np.nan)
    rows = np.isfinite(design).all(axis=1) & np.isfinite(target) & np.isfinite(weights) & (weights > 0)
    if int(rows.sum()) < k:
        return np.full(k, np.nan)
    a, b, w = design[rows], target[rows], weights[rows]
    if np.linalg.matrix_rank(a) < k:
        return np.full(k, np.nan)
    try:
        solution, _, rank, _ = np.linalg.lstsq(a * np.sqrt(w)[:, None], b * np.sqrt(w), rcond=None)
    except np.linalg.LinAlgError:
        return np.full(k, np.nan)
    if int(rank) < k or not np.isfinite(solution).all():
        return np.full(k, np.nan)
    return np.asarray(solution, dtype=float)


def _robust_irls(design, target, base_weights, s: SinkhornSettings):
    design, target, base_weights = (np.asarray(a, dtype=float) for a in (design, target, base_weights))
    solution = _weighted_solve(design, target, base_weights)
    if not np.isfinite(solution).all():
        return solution
    for _ in range(s.max_irls_iter):
        residuals = design @ solution - target
        scale = _robust_scale(np.abs(residuals))
        if not np.isfinite(scale):
            break
        ratio = np.abs(residuals) / (s.huber_delta * scale)
        huber = np.ones_like(ratio)
        huber[ratio > 1.0] = 1.0 / ratio[ratio > 1.0]
        new = _weighted_solve(design, target, base_weights * huber)
        if not np.isfinite(new).all():
            break
        converged = np.allclose(new, solution, rtol=1e-4, atol=1e-4)
        solution = new
        if converged:
            break
    residuals = design @ solution - target
    scale = _robust_scale(np.abs(residuals))
    if np.isfinite(scale):
        inliers = np.abs(residuals) <= s.outlier_sigma * scale
        k = int(design.shape[1])
        if int(inliers.sum()) >= max(s.min_inlier_views, k) and np.linalg.matrix_rank(design[inliers]) >= k:
            refit = _weighted_solve(design[inliers], target[inliers], base_weights[inliers])
            if np.isfinite(refit).all():
                solution = refit
    return solution


class _Evaluator:
    """Triangulates one trajectory alone (least squares on all tilts) for the merge: point, RMSE, support, inside."""

    def __init__(self, node_mapping, coords_by_tilt, tilt_angles, image_hw, tomo_zyx, s: SinkhornSettings):
        self.node_mapping, self.coords, self.image_hw, self.s = node_mapping, coords_by_tilt, image_hw, s
        self.all_tilts = sorted(set(tilt_angles))
        self.angles = np.array(self.all_tilts, dtype=np.float32)  # the original keeps the angles in float32
        z, y, x = tomo_zyx
        self.center = np.array([(x - 1) / 2.0, (y - 1) / 2.0, (z - 1) / 2.0])
        margin = np.array(EVALUATION_MARGIN_XYZ)
        self.lower, self.upper = margin, np.array([x - 1.0, y - 1.0, z - 1.0]) - margin

    def __call__(self, trajectory):
        try:
            kept = _keep_unique_tilt_trajectories([trajectory], self.node_mapping, 1)
            if not kept:
                return None
            xy = _observation_matrix(kept, self.node_mapping, self.coords, self.all_tilts, self.image_hw)
            points, rmse = triangulate_least_squares(xy, self.angles, self.s.weight_decay_per_deg)
            point = np.asarray(points[0], dtype=float)
            if not np.isfinite(point).all():
                return None
            r = float(rmse[0]) if np.isfinite(rmse[0]) else np.inf
            corner = point + self.center
            return {
                "point_3d": point,
                "rmse": r,
                "support": int(np.isfinite(xy).reshape(1, -1, 2).all(axis=2).sum()),
                "inside_tomo": bool(np.all((corner >= self.lower) & (corner <= self.upper))),
            }
        except Exception:
            return None


def merge_trajectories(trajectories, evaluations, node_mapping, evaluate, s: SinkhornSettings):
    """Merge trajectories whose 3D points are within ``merge_radius_3d_px``, then make them disjoint (``drop``).

    Returns the trajectories and counters. See the module docstring, step 5.
    """
    counts = {"merged_components": 0, "disjoint_dropped": 0, "disjoint_trimmed": 0}
    valid = [i for i, ev in enumerate(evaluations) if ev is not None and np.isfinite(ev["point_3d"]).all()]
    if not valid:
        return [], counts
    parent = list(range(len(valid)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    points = np.asarray([evaluations[i]["point_3d"] for i in valid], dtype=float)
    for a, b in cKDTree(points).query_pairs(float(s.merge_radius_3d_px)):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[rb] = ra
    components = defaultdict(list)
    for local, idx in enumerate(valid):
        components[find(local)].append(idx)

    output, output_evals = [], []
    for members in components.values():
        if len(members) == 1:
            output.append(set(trajectories[members[0]]))
            output_evals.append(evaluations[members[0]])
            continue
        candidates = defaultdict(list)
        max_support = 0
        for idx in members:
            ev = evaluations[idx]
            rmse = float(ev.get("rmse", np.inf))
            support = int(ev.get("support", len(trajectories[idx])))
            max_support = max(max_support, support)
            for gid in trajectories[idx]:
                key = round(float(node_mapping[gid][0]), 6)
                candidates[key].append((rmse if np.isfinite(rmse) else np.inf, -support, int(gid)))
        merged = {min(c)[2] for c in candidates.values()}
        merged_eval = evaluate(merged) if len(merged) > 1 else None
        merged_rmse = np.inf if merged_eval is None else float(merged_eval.get("rmse", np.inf))
        if (
            merged_eval is not None
            and np.isfinite(np.asarray(merged_eval["point_3d"], dtype=float)).all()
            and merged_eval.get("inside_tomo", False)
            and np.isfinite(merged_rmse)
            and merged_rmse <= s.residual_threshold_px
            and len(merged) >= max_support
        ):
            output.append(set(merged))
            output_evals.append(merged_eval)
            counts["merged_components"] += 1
        else:
            for idx in members:
                output.append(set(trajectories[idx]))
                output_evals.append(evaluations[idx])

    # Each pick stays with the best-fitting trajectory (lowest RMSE, then larger support, then earlier).
    before = [set(t) for t in output]
    owner = {}
    for k, trajectory in enumerate(output):
        ev = output_evals[k] or {}
        r = float(ev.get("rmse", np.inf))
        rank = (r if np.isfinite(r) else np.inf, -int(ev.get("support", len(trajectory))), k)
        for gid in trajectory:
            if gid not in owner or rank < owner[gid][0]:
                owner[gid] = (rank, k)
    assigned = {k: set() for k in range(len(output))}
    for gid, (_rank, k) in owner.items():
        assigned[k].add(int(gid))
    trimmed = {k for k in range(len(output)) if before[k] - assigned[k]}
    output = [set(assigned[k]) for k in range(len(output))]
    kept, kept_evals = [], []
    for k, trajectory in enumerate(output):
        if k not in trimmed:
            kept.append(trajectory)
            kept_evals.append(output_evals[k])
            continue
        counts["disjoint_trimmed"] += 1
        if len(trajectory) < 2:
            counts["disjoint_dropped"] += 1
            continue
        ev = evaluate(trajectory)
        rmse = np.inf if ev is None else float(ev.get("rmse", np.inf))
        if (
            ev is None
            or not np.isfinite(np.asarray(ev["point_3d"], dtype=float)).all()
            or not ev.get("inside_tomo", False)
            or not np.isfinite(rmse)
            or rmse > s.residual_threshold_px
        ):
            counts["disjoint_dropped"] += 1
            continue
        kept.append(trajectory)
        kept_evals.append(ev)
    return kept, counts


# ----------------------------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------------------------


def run_sinkhorn(
    coords_by_tilt: dict,
    tilt_angles: list[float],
    image_dims_hw: tuple[int, int],
    tomo_dims_zyx: tuple[int, int, int],
    settings: SinkhornSettings | None = None,
    device: torch.device | None = None,
    log=print,
) -> SinkhornResult:
    """Build 3D points from 2D picks with the Sinkhorn tracklet initialization (see the module docstring).

    Parameters
    ----------
    coords_by_tilt : dict of float to numpy.ndarray
        Tilt angle to ``(n, 3)`` aligned-frame picks ``x, y, score``, in the order of the STAR file.
    tilt_angles : list of float
        Every tilt angle of the stack (the ``.tlt``).
    image_dims_hw : tuple of int
        Aligned tilt-image height and width in pixels.
    tomo_dims_zyx : tuple of int
        Tomogram size; the merge only accepts points inside it (10 px margin in x, y; 5 px in z).
    settings : SinkhornSettings, optional
    device : torch.device, optional
        Defaults to CUDA when available.
    log : callable

    Returns
    -------
    SinkhornResult
        Points in the centered 3D frame: the near-zero group first, then the others.
    """
    s = settings or SinkhornSettings()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    counts: dict[str, int] = {}
    full_mapping = build_node_mapping(coords_by_tilt)
    full_gid = {(round(float(t), 6), int(i)): g for g, (t, i) in enumerate(full_mapping)}

    def to_full(trajectories, mapping):
        out = []
        for trajectory in trajectories:
            mapped = {full_gid.get((round(float(mapping[g][0]), 6), int(mapping[g][1]))) for g in trajectory}
            if None not in mapped and len(mapped) > 1:
                out.append(mapped)
        return out

    c = s.short_tilts_deg
    central = {k: v for k, v in coords_by_tilt.items() if -c <= k <= c}
    windows = []
    for center in window_centers(coords_by_tilt, s):
        lo, hi = center - c - s.window_tol_deg, center + c + s.window_tol_deg
        windows.append((center, {float(k): v for k, v in coords_by_tilt.items() if lo <= float(k) <= hi}))
    most = max(len(w) for w in [central, *(w for _, w in windows)])
    if most <= s.min_seed_matches:
        raise ValueError(
            f"Sinkhorn init: the tilt windows hold at most {most} tilts and need {s.min_seed_matches + 1}; "
            f"use a larger --short_tilts (now {c:g} degrees)"
        )

    # Central window: seeded at the flattest tilt, then on the non-zero tilts.
    first, mapping, (tracking, stats) = _window_trajectories(central, s, device, image_dims_hw[1], counts)
    used = set().union(*first) if first else set()
    second = extract_nonzero_trajectories(tracking, stats, mapping, s, used)
    second = [t for t in second if not has_zero_view(t, mapping, s.zero_tilt_tol_deg)]
    counts["central_trajectories"] = len(first) + len(second)

    candidates, seen = [], set()
    for trajectory in to_full(first + second, mapping):
        if frozenset(trajectory) not in seen:
            seen.add(frozenset(trajectory))
            candidates.append(trajectory)
    for center, window in windows:
        if len(window) < 2:
            continue
        local, local_mapping, _ = _window_trajectories(window, s, device, image_dims_hw[1], counts, seed_tilt=center)
        for trajectory in to_full(local, local_mapping):
            if frozenset(trajectory) not in seen:
                seen.add(frozenset(trajectory))
                candidates.append(trajectory)
    counts["candidates"] = len(candidates)

    evaluate = _Evaluator(full_mapping, coords_by_tilt, tilt_angles, image_dims_hw, tomo_dims_zyx, s)
    evaluations = [evaluate(t) for t in candidates]
    keep = [
        i
        for i, ev in enumerate(evaluations)
        if ev is not None and np.isfinite(ev["rmse"]) and ev["rmse"] <= s.residual_threshold_px
    ]
    counts["pruned_by_residual"] = len(candidates) - len(keep)
    merged, merge_counts = merge_trajectories(
        [candidates[i] for i in keep], [evaluations[i] for i in keep], full_mapping, evaluate, s
    )
    counts.update(merge_counts)
    counts["accepted_trajectories"] = len(merged)

    zero = [t for t in merged if has_zero_view(t, full_mapping, s.zero_tilt_tol_deg)]
    other = [t for t in merged if not has_zero_view(t, full_mapping, s.zero_tilt_tol_deg)]

    def long_enough(t):
        return len({full_mapping[g][0] for g in t}) >= s.min_length

    zero, other = [t for t in zero if long_enough(t)], [t for t in other if long_enough(t)]
    all_tilts = sorted(set(tilt_angles))
    angles = np.array(all_tilts, dtype=np.float32)
    points = np.empty((0, 3))
    if zero or other:
        xy = _observation_matrix(zero + other, full_mapping, coords_by_tilt, all_tilts, image_dims_hw)
        points = triangulate_robust(xy, angles, s)
    counts["triangulated"] = int(len(points))
    log(
        f"Sinkhorn init: {counts['candidates']} candidate trajectories, {counts['pruned_by_residual']} over the "
        f"residual threshold, {counts['merged_components']} merges, {counts['disjoint_dropped']} dropped by "
        f"disjointedness, {len(points)} points (search radius {s.search_radius_px:g} px)"
    )
    return SinkhornResult(X_3d=points, trajectories=zero + other, node_mapping=full_mapping, stage_counts=counts)
