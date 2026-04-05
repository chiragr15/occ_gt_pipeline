from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud

from occ.main.io import load_gt_npz
from occ.main.types import GridSpec
from occ.data.nuscenes_adapter import NuScenesAdapter
from occ.gt.sweeps import load_multi_sweep_points


def points_to_voxels(points_xyz: np.ndarray, grid: GridSpec) -> np.ndarray:
    # Convert 3D lidar points to voxel indices and clip within grind bounds
    x0, x1 = grid.x_range
    y0, y1 = grid.y_range
    z0, z1 = grid.z_range
    vx, vy, vz = grid.voxel_size

    ix = np.floor((points_xyz[:, 0] - x0) / vx).astype(np.int32)
    iy = np.floor((points_xyz[:, 1] - y0) / vy).astype(np.int32)
    iz = np.floor((points_xyz[:, 2] - z0) / vz).astype(np.int32)

    X, Y, Z = grid.shape
    m = (ix >= 0) & (ix < X) & (iy >= 0) & (iy < Y) & (iz >= 0) & (iz < Z)
    vox = np.stack([ix[m], iy[m], iz[m]], axis=1)

    if vox.size == 0:
        return vox

    return np.unique(vox, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_file", required=True)
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--free_id", type=int, default=0, help="fallback if GT meta does not include ids")
    ap.add_argument("--unknown_id", type=int, default=255, help="fallback if GT meta does not include ids")
    ap.add_argument("--max_points", type=int, default=200000, help="Optional cap for speed")
    ap.add_argument("--num_sweeps", type=int, default=1)
    ap.add_argument("--max_sweep_age_sec", type=float, default=0.5)
    args = ap.parse_args()

    gt_path = Path(args.gt_file)
    gt = load_gt_npz(gt_path)

    # GridSpec from GT meta
    g = gt.meta["grid"]
    grid = GridSpec(
        x_range=tuple(g["x_range"]),
        y_range=tuple(g["y_range"]),
        z_range=tuple(g["z_range"]),
        voxel_size=tuple(g["voxel_size"]),
    )

    # IDs: prefer GT meta, else fall back to args
    ids_meta = (gt.meta.get("ids") or {})
    free_id = int(ids_meta.get("free", args.free_id))
    unknown_id = int(ids_meta.get("unknown", args.unknown_id))

    # token using same file name convention
    stem = gt_path.stem
    token = stem.split("_")[0]

    # Adapter for sample.lidar_path, Devkit for sweep aggregation
    adapter = NuScenesAdapter(dataroot=args.dataroot, version=args.version, verbose=False)
    sample = adapter.get_sample(token)

    nusc_devkit = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    # Load points (single sweep vs multi sweep)
    if args.num_sweeps <= 1:
        pc = LidarPointCloud.from_file(sample.lidar_path)
        pts = pc.points[:3, :].T
    else:
        pts = load_multi_sweep_points(
            nusc=nusc_devkit,
            sample_token=token,
            num_sweeps=args.num_sweeps,
            max_age_sec=args.max_sweep_age_sec,
        )

    # Optional speed cap
    if pts.shape[0] > args.max_points:
        pts = pts[np.random.choice(pts.shape[0], args.max_points, replace=False)]

    hit_vox = points_to_voxels(pts, grid)
    if hit_vox.size == 0:
        print("No hit voxels fell inside the grid bounds.")
        return

    sem = gt.semantics
    obs = gt.mask_lidar.astype(bool)

    ix, iy, iz = hit_vox[:, 0], hit_vox[:, 1], hit_vox[:, 2]
    hit_obs = obs[ix, iy, iz]
    hit_sem = sem[ix, iy, iz]

    # A "good" hit voxel should be marked occupied (i.e., not free/unknown) when observed
    hit_occ = hit_obs & (hit_sem != free_id) & (hit_sem != unknown_id)

    num_hit = int(hit_vox.shape[0])
    num_hit_obs = int(hit_obs.sum())
    num_hit_occ = int(hit_occ.sum())
    agreement = num_hit_occ / max(num_hit_obs, 1)

    # Useful misses breakdown (optional but informative)
    miss_free = int((hit_obs & (hit_sem == free_id)).sum())
    miss_unk = int((hit_obs & (hit_sem == unknown_id)).sum())

    print(f"GT file: {gt_path.name}")
    print(f"token: {token}")
    print(f"raw_points_used: {pts.shape[0]}")
    print(f"unique_hit_voxels_in_grid: {num_hit}")
    print(f"hit_voxels_observed: {num_hit_obs}")
    print(f"hit_voxels_marked_occupied: {num_hit_occ}")
    print(f"hit_agreement(occ|observed_hits): {agreement:.4f}")
    print(f"misses_free_on_hit: {miss_free}")
    print(f"misses_unknown_on_hit: {miss_unk}")
    print(f"ids_used: free={free_id} unknown={unknown_id}")


if __name__ == "__main__":
    main()