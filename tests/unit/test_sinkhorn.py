import numpy as np
import torch
from scipy.spatial import cKDTree

from jolt.sinkhorn import SinkhornSettings, merge_trajectories, run_sinkhorn, sinkhorn_normalization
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
