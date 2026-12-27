import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree

from jolt.sinkhorn import (
    SinkhornSettings,
    cosine_stretch,
    keep_reciprocal,
    match_tilt_pairs,
    merge_trajectories,
    run_sinkhorn,
    sinkhorn_normalization,
    triangulate_least_squares,
    triangulate_robust,
)
from tests.synthetic import synthetic_picks


def test_sinkhorn_recovers_synthetic_particles():
    pts, picks, tilts = synthetic_picks(n_particles=25)
    result = run_sinkhorn(
        picks, tilts, (256, 256), (80, 256, 256), SinkhornSettings(), device=torch.device("cpu"), log=lambda m: None
    )
    d, _ = cKDTree(result.X_3d).query(pts)
    assert np.all(d < 1.5)
    assert len(result.X_3d) == 25
    # Each pick is used by at most one point.
    gids = [g for t in result.trajectories for g in t]
    assert len(gids) == len(set(gids))


def test_normalization_square_marginals():
    rng = np.random.default_rng(0)
    p = sinkhorn_normalization(torch.as_tensor(rng.uniform(0, 1, (21, 21)), dtype=torch.float32), check_interval=25)
    assert torch.allclose(p[:-1].sum(dim=1), torch.ones(20), atol=1e-3)


def test_merge_near_duplicates_into_one():
    # Two trajectories at the same 3D point whose union is no larger than the bigger one must become one.
    node_mapping = [(-3.0, 0), (0.0, 0), (3.0, 0), (6.0, 0)]
    trajectories = [{0, 1, 2}, {1, 2, 3}]
    ev = {"point_3d": np.zeros(3), "rmse": 0.5, "support": 3, "inside_tomo": True}
    merged_ev = {"point_3d": np.zeros(3), "rmse": 0.6, "support": 4, "inside_tomo": True}
    out, counts = merge_trajectories(trajectories, [ev, ev], node_mapping, lambda t: merged_ev, SinkhornSettings())
    assert out == [{0, 1, 2, 3}]
    assert counts["merged_components"] == 1


def test_disjoint_beyond_merge_radius():
    # Trajectories sharing picks but too far apart to merge still end up disjoint.
    node_mapping = [(-3.0, 0), (0.0, 0), (3.0, 0), (6.0, 0), (9.0, 0)]
    trajectories = [{0, 1, 2}, {2, 3, 4}]
    evs = [
        {"point_3d": np.zeros(3), "rmse": 0.5, "support": 3, "inside_tomo": True},
        {"point_3d": np.full(3, 50.0), "rmse": 1.0, "support": 3, "inside_tomo": True},
    ]

    def evaluate(t):
        return {"point_3d": np.full(3, 50.0), "rmse": 1.0, "support": len(t), "inside_tomo": True}

    out, counts = merge_trajectories(trajectories, evs, node_mapping, evaluate, SinkhornSettings())
    assert out == [{0, 1, 2}, {3, 4}]
    assert counts["disjoint_trimmed"] == 1


def _run(picks, tilts, settings, image_hw=(630, 630), tomo_zyx=(200, 630, 630)):
    return run_sinkhorn(picks, tilts, image_hw, tomo_zyx, settings, device=torch.device("cpu"), log=lambda m: None)


def test_wider_windows_recover_particles_at_ten_degree_steps():
    tilts = list(np.arange(-60.0, 61.0, 10.0))
    pts, picks, _ = synthetic_picks(n_particles=40, tilts=tilts, image_hw=(630, 630), depth=60)
    wide = SinkhornSettings(short_tilts_deg=20.0, off_axis_centers_deg=(20.0, -20.0), cosine_stretch=True)
    d, _ = cKDTree(_run(picks, tilts, wide).X_3d).query(pts)
    assert np.mean(d < 2.0) > 0.9


def test_windows_too_narrow_for_the_tilt_step_raise():
    tilts = list(np.arange(-60.0, 61.0, 10.0))
    _, picks, _ = synthetic_picks(n_particles=10, tilts=tilts)
    with pytest.raises(ValueError, match="--short_tilts"):
        _run(picks, tilts, SinkhornSettings(), (256, 256), (80, 256, 256))


def test_cosine_stretch_moves_x_about_the_tilt_axis_only():
    xy = torch.tensor([[314.5, 10.0], [629.0, 20.0], [0.0, 30.0]])
    out = cosine_stretch(xy, 12.0, 18.0, 630)
    ratio = np.cos(np.radians(18.0)) / np.cos(np.radians(12.0))
    assert torch.allclose(out[:, 1], xy[:, 1])
    assert np.allclose(out[:, 0].numpy(), 314.5 + (xy[:, 0].numpy() - 314.5) * ratio, atol=1e-4)
    assert abs(float(out[1, 0]) - 629.0) > 8.0  # 8.7 px at the image edge


def test_cosine_stretch_links_particles_far_from_the_axis():
    # In-plane particles near the image edge: the identity map misses their match with a small radius.
    tilts = [40.0, 45.0, 50.0]
    x = np.array([-290.0, -270.0, 270.0, 290.0])
    corner = {
        t: np.column_stack([x * np.cos(np.radians(t)) + 314.5, [100.0, 200, 300, 400], np.ones(4)]) for t in tilts
    }
    for stretch, matched in ((False, 0), (True, 4)):
        s = SinkhornSettings(search_radius_px=8.0, cosine_stretch=stretch)
        p = match_tilt_pairs(corner, s, torch.device("cpu"), image_width=630)[(40.0, 50.0)]
        assert int((p[:4].argmax(dim=1) == torch.arange(4)).sum()) == matched


def test_tracks_without_a_near_zero_view_reject_an_outlier():
    # Only tilts from 6 deg on; one pick of the first particle is 9 px off across the tilt axis.
    tilts = np.arange(6.0, 28.0, 3.0)
    points = np.array([[40.0, -20.0, 25.0], [-60.0, 40.0, 0.0], [-20.0, 80.0, 10.0], [70.0, -70.0, -10.0]])
    c, s = np.cos(np.radians(tilts)), np.sin(np.radians(tilts))
    uv = np.stack([points[:, :1] * c + points[:, 2:] * s, np.repeat(points[:, 1:2], len(tilts), axis=1)], axis=2)
    uv[0, 5, 0] += 9.0

    settings = SinkhornSettings()
    robust = triangulate_robust(uv.reshape(4, -1), tilts, settings)
    plain, _ = triangulate_least_squares(uv.reshape(4, -1), tilts, settings.weight_decay_per_deg)
    assert np.linalg.norm(robust - points, axis=1).max() < 0.1 < np.linalg.norm(plain[0] - points[0])

    # run_sinkhorn uses the robust solve for these tracks.
    picks = {
        float(t): np.column_stack([uv[:, j, 0] + 127.5, 127.5 - uv[:, j, 1], np.ones(4)]) for j, t in enumerate(tilts)
    }
    window = SinkhornSettings(short_tilts_deg=11.0, off_axis_centers_deg=(16.0,))
    d, _ = cKDTree(_run(picks, tilts, window, (256, 256), (120, 256, 256)).X_3d).query(points)
    assert d.max() < 0.1


def test_only_reciprocal_matches_are_kept():
    # Picks 0 and 1 (tilt 0) both prefer pick 2 (tilt 3), which prefers 1: only 1-2 is reciprocal.
    node_mapping = [(0.0, 0), (0.0, 1), (3.0, 0), (3.0, 1)]
    tracking = {
        0: {3.0: (2, 0, False, 0.6)},
        1: {3.0: (2, 0, False, 0.7)},
        2: {0.0: (1, 1, False, 0.7)},
        3: {0.0: (-1, 2, True, 0.9)},
    }
    cleaned, kept, removed = keep_reciprocal(tracking, node_mapping)
    assert (kept, removed) == (2, 1)
    assert cleaned[0][3.0] == (-1, 0, True, 0.6)
    assert cleaned[1] == tracking[1] and cleaned[2] == tracking[2] and cleaned[3] == tracking[3]
    assert tracking[0][3.0][0] == 2  # the input is not changed


def test_search_region_is_a_circle():
    # Same distance along x and y gives the same match probability, and nothing beyond the radius matches.
    s = SinkhornSettings(search_radius_px=12.0)
    row = {}
    for name, xy in {"x": (111.0, 100.0), "y": (100.0, 111.0), "outside": (112.5, 100.0)}.items():
        picks = {40.0: np.array([[100.0, 100.0]]), 43.0: np.array([xy])}
        row[name] = match_tilt_pairs(picks, s, torch.device("cpu"))[(40.0, 43.0)][0]
    assert torch.allclose(row["x"], row["y"])
    assert row["x"][0] > 1e-2 and row["outside"][0] < 1e-3


def test_default_windows_center_on_every_tilt_within_30_degrees():
    from jolt.sinkhorn import window_centers

    fine = window_centers(np.arange(-45, 46, 3), SinkhornSettings())
    assert fine == tuple(float(t) for t in range(-30, 31, 3) if t != 0)  # 0 is the central window
    assert window_centers([-40.0, -30.02, -10.0, 0.4, 10.0, 30.05, 31.0], SinkhornSettings()) == (
        -30.02,
        -10.0,
        10.0,
        30.05,
    )
    assert window_centers([-10.0, 0.0, 10.0], SinkhornSettings(off_axis_centers_deg=(20.0,))) == (20.0,)
    assert window_centers([-10.0, 0.0, 10.0], SinkhornSettings(off_axis_centers_deg=())) == ()
