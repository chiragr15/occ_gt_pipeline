# Visualize GT as BEV slize(single z index)/ BEV collapsed(across z index)/ Lidar Point Hit Overlay
from __future__ import annotations

from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from occ.data.nuscenes_adapter import NuScenesAdapter
from occ.main.types import GridSpec
from occ.gt.sweeps import load_multi_sweep_points

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from occ.main.io import load_gt_npz


def points_to_voxels(points_xyz: np.ndarray, grid: GridSpec) -> np.ndarray:
    # Convert 3D lidar points to voxel inde(i,j,k) and clip boundaries
    # Check GT at each converted voxel location to verify hit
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

    # unique voxel indices
    vox = np.unique(vox, axis=0)
    return vox


def make_bev_slice(gt, z: int, free_id: int = 0):
    sem = gt.semantics
    obs = gt.mask_lidar.astype(bool)

    sem_z = sem[:, :, z]
    obs_z = obs[:, :, z]

    bev = np.zeros_like(sem_z, dtype=np.uint8)
    bev[obs_z] = 1
    bev[obs_z & (sem_z != free_id)] = 2
    return bev


def make_bev_collapsed(gt, free_id: int = 0):
    sem = gt.semantics        # (X,Y,Z)
    obs = gt.mask_lidar.astype(bool)

    occ_any = np.any((sem != free_id) & obs, axis=2)
    obs_any = np.any(obs, axis=2)

    bev = np.zeros_like(obs_any, dtype=np.uint8)
    bev[obs_any] = 1
    bev[occ_any] = 2
    return bev

def save_bev_with_hits(gt, hit_vox, out_png: Path):
    sem = gt.semantics
    obs = gt.mask_lidar.astype(bool)

    free_id = gt.meta["ids"]["free"]
    unknown_id = gt.meta["ids"]["unknown"]

    bev = make_bev_collapsed(gt, free_id=free_id)

    ix, iy, iz = hit_vox[:, 0], hit_vox[:, 1], hit_vox[:, 2]
    hit_sem = sem[ix, iy, iz]
    hit_obs = obs[ix, iy, iz]

    # categorize hits (only care about observed hits)
    good = hit_obs & (hit_sem != free_id) & (hit_sem != unknown_id)
    bad_free = hit_obs & (hit_sem == free_id)
    bad_unk = hit_obs & (hit_sem == unknown_id)
    bad_unobs = ~hit_obs  # should be ~0 if your pipeline is correct

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 7))
    plt.imshow(bev.T, origin="lower")
    plt.title(f"{out_png.stem} | BEV + hit overlay")

    # x-axis is ix, y-axis is iy; transpose in imshow means we plot (ix,iy) as (x,y) with .T
    # so scatter uses (ix, iy) but with swapped order due to transpose -> scatter (ix, iy) on same basis works
    plt.scatter(ix[good], iy[good], s=3, marker=".", label="hit->occupied")
    plt.scatter(ix[bad_free], iy[bad_free], s=6, marker="x", label="hit->FREE")
    plt.scatter(ix[bad_unk], iy[bad_unk], s=6, marker="+", label="hit->UNK")
    if bad_unobs.any():
        plt.scatter(ix[bad_unobs], iy[bad_unobs], s=8, marker="o", facecolors="none", label="hit->UNOBS")

    plt.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()

def save_png(arr: np.ndarray, out_png: Path, title: str):
    out_png.parent.mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.imshow(arr.T, origin="lower")
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_file", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--z", type=int, default=None)
    ap.add_argument("--collapse_z", action="store_true")
    ap.add_argument("--free_id", type=int, default=0)
    ap.add_argument("--overlay_hits", action="store_true")
    ap.add_argument("--dataroot", default=None)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--num_sweeps", type=int, default=1)
    ap.add_argument("--max_sweep_age_sec", type=float, default=0.5)
    ap.add_argument("--max_points", type=int, default=200000)
    args = ap.parse_args()

    gt_path = Path(args.gt_file)
    out_dir = Path(args.out_dir)

    gt = load_gt_npz(gt_path)
    if args.overlay_hits:
        if args.dataroot is None:
            raise SystemExit("--overlay_hits requires --dataroot")

        # Extract token from filename
        token = gt_path.stem.split("_")[0]

        # Build grid from GT meta (important!)
        g = gt.meta["grid"]
        grid = GridSpec(
            x_range=tuple(g["x_range"]),
            y_range=tuple(g["y_range"]),
            z_range=tuple(g["z_range"]),
            voxel_size=tuple(g["voxel_size"]),
        )

        # Load LiDAR points
        adapter = NuScenesAdapter(
            dataroot=args.dataroot,
            version=args.version,
            verbose=False,
        )
        sample = adapter.get_sample(token)

        if args.num_sweeps <= 1:
            pc = LidarPointCloud.from_file(sample.lidar_path)
            pts = pc.points[:3, :].T
        else:
            nusc = NuScenes(
                version=args.version,
                dataroot=args.dataroot,
                verbose=False,
            )
            pts = load_multi_sweep_points(
                nusc=nusc,
                sample_token=token,
                num_sweeps=args.num_sweeps,
                max_age_sec=args.max_sweep_age_sec,
            )

        if pts.shape[0] > args.max_points:
            pts = pts[np.random.choice(pts.shape[0], args.max_points, replace=False)]

        hit_vox = points_to_voxels(pts, grid)

        out_path = out_dir / f"{gt_path.stem}_bev_hits.png"
        save_bev_with_hits(gt, hit_vox, out_path)
        print(f"Wrote: {out_path}")
        return


    # ---- NORMAL VISUALIZATION MODES ----
    X, Y, Z = gt.semantics.shape

    if args.collapse_z:
        bev = make_bev_collapsed(gt, free_id=gt.meta["ids"]["free"])
        out_path = out_dir / f"{gt_path.stem}_bev_collapsed.png"
        save_png(bev, out_path, f"{gt_path.stem} | BEV collapsed")
        print(f"Wrote: {out_path}")
    else:
        z = args.z if args.z is not None else (Z // 2)
        bev = make_bev_slice(gt, z=z, free_id=gt.meta["ids"]["free"])
        out_path = out_dir / f"{gt_path.stem}_bev_z{z}.png"
        save_png(bev, out_path, f"{gt_path.stem} | BEV slice z={z}")
        print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()