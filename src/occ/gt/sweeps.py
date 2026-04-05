
from __future__ import annotations

import numpy as np
from nuscenes.utils.data_classes import LidarPointCloud
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion


def load_multi_sweep_points(
    nusc,
    sample_token: str,
    num_sweeps: int = 1,
    max_age_sec: float = 0.5,
) -> np.ndarray:
    """
    Aggregate up to num_sweeps LIDAR_TOP sweeps into the *current* LIDAR_TOP frame.

    Args:
        nusc: NuScenes devkit instance
        sample_token: nuScenes 'sample' token
        num_sweeps: number of sweeps to aggregate (>=1)
        max_age_sec: stop when sweeps are older than this

    Returns:
        (N,3) float32 points in current LIDAR_TOP frame
    """
    srec = nusc.get("sample", sample_token)
    sd0 = nusc.get("sample_data", srec["data"]["LIDAR_TOP"])
    t0 = sd0["timestamp"] * 1e-6  # seconds

    # Precompute global -> current lidar
    cs0 = nusc.get("calibrated_sensor", sd0["calibrated_sensor_token"])
    pose0 = nusc.get("ego_pose", sd0["ego_pose_token"])

    T_ego0_to_lidar0 = transform_matrix(cs0["translation"], Quaternion(cs0["rotation"]), inverse=True)
    T_global_to_ego0 = transform_matrix(pose0["translation"], Quaternion(pose0["rotation"]), inverse=True)

    points_all = []
    sd = sd0

    for _ in range(max(1, int(num_sweeps))):
        tk = sd["timestamp"] * 1e-6
        if (t0 - tk) > float(max_age_sec):
            break

        # points in sweep lidar frame
        pc = LidarPointCloud.from_file(nusc.get_sample_data_path(sd["token"]))
        pts = pc.points[:3, :].T.astype(np.float32)

        # sweep lidar -> global
        cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
        pose = nusc.get("ego_pose", sd["ego_pose_token"])

        T_lidar_to_ego = transform_matrix(cs["translation"], Quaternion(cs["rotation"]), inverse=False)
        T_ego_to_global = transform_matrix(pose["translation"], Quaternion(pose["rotation"]), inverse=False)

        # sweep lidar -> current lidar
        T = T_ego0_to_lidar0 @ T_global_to_ego0 @ T_ego_to_global @ T_lidar_to_ego

        pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1)
        pts0 = (T @ pts_h.T).T[:, :3]

        points_all.append(pts0)

        if not sd["prev"]:
            break
        sd = nusc.get("sample_data", sd["prev"])

    if not points_all:
        return np.zeros((0, 3), dtype=np.float32)

    return np.concatenate(points_all, axis=0)