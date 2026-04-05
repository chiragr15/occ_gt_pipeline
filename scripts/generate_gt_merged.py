# Stand alone GT generation code(Similar to a third party plugable script, includes backegnd, cli and writing output)
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud

from occ.main.types import GridSpec, OccupancyGT
from occ.main.io import save_gt_npz


# -------------------------
# Utils: lidarseg lookup
# -------------------------
def build_lidarseg_index(nusc: NuScenes) -> Dict[str, str]:
    """Map LIDAR_TOP sample_data_token -> lidarseg label file path."""
    idx: Dict[str, str] = {}
    if not hasattr(nusc, "lidarseg"):
        return idx
    for rec in nusc.lidarseg:
        sd_token = rec.get("sample_data_token")
        fn = rec.get("filename")
        if sd_token and fn:
            idx[sd_token] = str(Path(nusc.dataroot) / fn)
    return idx


# -------------------------
# Grid helpers
# -------------------------
def world_to_voxel(xyz: np.ndarray, grid: GridSpec) -> np.ndarray:
    x0, _ = grid.x_range
    y0, _ = grid.y_range
    z0, _ = grid.z_range
    vx, vy, vz = grid.voxel_size
    ijk = np.empty_like(xyz, dtype=np.int32)
    ijk[:, 0] = np.floor((xyz[:, 0] - x0) / vx).astype(np.int32)
    ijk[:, 1] = np.floor((xyz[:, 1] - y0) / vy).astype(np.int32)
    ijk[:, 2] = np.floor((xyz[:, 2] - z0) / vz).astype(np.int32)
    return ijk


def in_bounds(ijk: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
    X, Y, Z = shape
    return (
        (ijk[:, 0] >= 0) & (ijk[:, 0] < X) &
        (ijk[:, 1] >= 0) & (ijk[:, 1] < Y) &
        (ijk[:, 2] >= 0) & (ijk[:, 2] < Z)
    )


# 3D DDA - voxel traversal(approx)
def voxel_line_dda(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    # Get direction, choose number of steps, interpolate in continuous voxel space, round to integer voxel, remove duplicates
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    d = b - a
    steps = int(np.max(np.abs(d)))
    if steps <= 0:
        return np.round(a).astype(np.int32)[None, :]
    t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None]
    pts = a[None, :] + t * d[None, :]
    vox = np.round(pts).astype(np.int32)
    keep = np.ones((vox.shape[0],), dtype=bool)
    keep[1:] = np.any(vox[1:] != vox[:-1], axis=1)
    return vox[keep]



# Voxel densification by Closing(dilation+erosion)
def dilate_3d(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        # 6 neighborhood
        m = (
            p[1:-1,1:-1,1:-1] |
            p[2:,1:-1,1:-1] | p[:-2,1:-1,1:-1] |
            p[1:-1,2:,1:-1] | p[1:-1,:-2,1:-1] |
            p[1:-1,1:-1,2:] | p[1:-1,1:-1,:-2]
        )
    return m


def erode_3d(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    m = mask.copy()
    for _ in range(iters):
        p = np.pad(m, 1, mode="constant", constant_values=False)
        # 6-neighborhood 
        m = (
            p[1:-1,1:-1,1:-1] &
            p[2:,1:-1,1:-1] & p[:-2,1:-1,1:-1] &
            p[1:-1,2:,1:-1] & p[1:-1,:-2,1:-1] &
            p[1:-1,1:-1,2:] & p[1:-1,1:-1,:-2]
        )
    return m


def closing_3d(mask: np.ndarray, iters: int = 1) -> np.ndarray:
    return erode_3d(dilate_3d(mask, iters=iters), iters=iters)



# Semantic labeling with NN and gating
def semantic_assign_nn_with_gate(
    dense_xyz: np.ndarray,
    labeled_xyz: np.ndarray,
    labeled_cls: np.ndarray,
    d_max: float,
    k: int = 1,
    vote_tau: float = 0.6,
    unknown_id: int = 255,
) -> np.ndarray:
    # Assign labels based on KNN and gating(distance < d_max; and majority voting)
    if labeled_xyz.shape[0] == 0:
        return np.full((dense_xyz.shape[0],), unknown_id, dtype=np.int32)

    # Blockwise distance compute to limit peak memory.
    out = np.full((dense_xyz.shape[0],), unknown_id, dtype=np.int32)
    block = 2000
    for s in range(0, dense_xyz.shape[0], block):
        e = min(s + block, dense_xyz.shape[0])
        P = dense_xyz[s:e]  # (B,3)
        # distances squared: (B, M)
        d2 = np.sum((P[:, None, :] - labeled_xyz[None, :, :]) ** 2, axis=2)
        if k <= 1:
            j = np.argmin(d2, axis=1)
            d = np.sqrt(d2[np.arange(e - s), j])
            ok = d <= d_max
            out[s:e][ok] = labeled_cls[j[ok]].astype(np.int32)
        else:
            # KNN
            j = np.argpartition(d2, kth=k-1, axis=1)[:, :k]
            dmin = np.sqrt(np.min(d2[np.arange(e - s)[:, None], j], axis=1))
            ok = dmin <= d_max
            cls_k = labeled_cls[j]
            # majority vote
            for bi in range(e - s):
                if not ok[bi]:
                    continue
                vals = cls_k[bi].astype(np.int32)
                counts = np.bincount(vals, minlength=256)
                c = int(np.argmax(counts))
                if counts[c] / float(k) >= vote_tau:
                    out[s + bi] = c
    return out


# Main GT generation
def generate_gt(
    nusc: NuScenes,
    lidarseg_idx: Dict[str, str],
    sample_token: str,
    grid: GridSpec,
    free_id: int,
    unknown_id: int,
    occupied_id_binary: int,
    use_semantic: bool,
    semantic_dmax: float,
    semantic_k: int,
    semantic_vote_tau: float,
    densify_closing_iters: int,
) -> OccupancyGT:
    sample = nusc.get("sample", sample_token)
    sd_token = sample["data"]["LIDAR_TOP"]
    sd = nusc.get("sample_data", sd_token)

    lidar_path = nusc.get_sample_data_path(sd_token)
    pc = LidarPointCloud.from_file(lidar_path).points[:3].T  # (N,3)

    labels = None
    if use_semantic:
        seg_path = lidarseg_idx.get(sd_token)
        if seg_path is None:
            raise RuntimeError(f"No lidarseg file for sample_data_token={sd_token}")
        labels = np.fromfile(seg_path, dtype=np.uint8)
        if labels.shape[0] != pc.shape[0]:
            raise RuntimeError(f"lidarseg length {labels.shape[0]} != points {pc.shape[0]}")

    X, Y, Z = grid.shape
    semantics = np.full((X, Y, Z), unknown_id, dtype=np.int32)
    mask_lidar = np.zeros((X, Y, Z), dtype=np.bool_)

    # origin voxel
    origin_ijk = world_to_voxel(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), grid)[0]
    if not (0 <= origin_ijk[0] < X and 0 <= origin_ijk[1] < Y and 0 <= origin_ijk[2] < Z):
        raise RuntimeError("Origin (0,0,0) outside grid. Expand grid ranges.")

    # voxelize hits
    ijk = world_to_voxel(pc, grid)
    m = in_bounds(ijk, grid.shape)
    ijk = ijk[m]
    pc_in = pc[m]
    labels_in = labels[m] if labels is not None else None

    # Intial Occupancy Hits
    occ_mask = np.zeros((X, Y, Z), dtype=np.bool_)
    occ_mask[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

    # Densification
    if densify_closing_iters > 0:
        occ_mask = closing_3d(occ_mask, iters=densify_closing_iters)

    # Ray Carving
    for hit in ijk:
        line = voxel_line_dda(origin_ijk, hit)
        if line.shape[0] > 1:
            free_vox = line[:-1]
            fx, fy, fz = free_vox[:, 0], free_vox[:, 1], free_vox[:, 2]
            unk = semantics[fx, fy, fz] == unknown_id
            semantics[fx[unk], fy[unk], fz[unk]] = free_id
            mask_lidar[fx, fy, fz] = True

        x, y, z = int(hit[0]), int(hit[1]), int(hit[2])
        mask_lidar[x, y, z] = True

    # Occupied semantics assignment
    semantics[occ_mask] = occupied_id_binary
    mask_lidar[occ_mask] = True

    if use_semantic:
        # Assign semantic labels only to observed centroids
        occ_idx = np.argwhere(occ_mask)
        if occ_idx.shape[0] > 0 and pc_in.shape[0] > 0 and labels_in is not None:
            # voxel center positions in meters
            x0, _ = grid.x_range
            y0, _ = grid.y_range
            z0, _ = grid.z_range
            vx, vy, vz = grid.voxel_size
            dense_xyz = np.stack([
                x0 + (occ_idx[:, 0] + 0.5) * vx,
                y0 + (occ_idx[:, 1] + 0.5) * vy,
                z0 + (occ_idx[:, 2] + 0.5) * vz,
            ], axis=1).astype(np.float32)

            labeled_xyz = pc_in.astype(np.float32)
            labeled_cls = labels_in.astype(np.int32)

            cls_dense = semantic_assign_nn_with_gate(
                dense_xyz=dense_xyz,
                labeled_xyz=labeled_xyz,
                labeled_cls=labeled_cls,
                d_max=semantic_dmax,
                k=semantic_k,
                vote_tau=semantic_vote_tau,
                unknown_id=unknown_id,
            )

            # Only overwrite occupied voxels with semantic class if not unknown
            ok = cls_dense != unknown_id
            occ_ok = occ_idx[ok]
            semantics[occ_ok[:, 0], occ_ok[:, 1], occ_ok[:, 2]] = cls_dense[ok].astype(np.int32)

    meta = {
        "backend": "merged_occ3d_surroundocc_v1",
        "sample_token": sample_token,
        "timestamp": sd["timestamp"],
        "frame": "ego_lidar",
        "grid": {
            "x_range": grid.x_range,
            "y_range": grid.y_range,
            "z_range": grid.z_range,
            "voxel_size": grid.voxel_size,
            "shape": grid.shape,
        },
        "ids": {
            "free": free_id,
            "unknown": unknown_id,
            "occupied_binary": occupied_id_binary,
        },
        "use_semantic": bool(use_semantic),
        "semantic_gate": {"d_max": semantic_dmax, "k": semantic_k, "vote_tau": semantic_vote_tau},
        "densify_closing_iters": densify_closing_iters,
    }

    return OccupancyGT(
        semantics=semantics,
        mask_lidar=mask_lidar,
        mask_camera=None,
        meta=meta,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_samples", type=int, default=10)

    ap.add_argument("--use_semantic", action="store_true")
    ap.add_argument("--semantic_dmax", type=float, default=0.8)
    ap.add_argument("--semantic_k", type=int, default=1)
    ap.add_argument("--semantic_vote_tau", type=float, default=0.6)

    ap.add_argument("--densify_closing_iters", type=int, default=1)

    # Grid (Occ3D-ish defaults)
    ap.add_argument("--x0", type=float, default=-40.0)
    ap.add_argument("--x1", type=float, default=40.0)
    ap.add_argument("--y0", type=float, default=-40.0)
    ap.add_argument("--y1", type=float, default=40.0)
    ap.add_argument("--z0", type=float, default=-1.0)
    ap.add_argument("--z1", type=float, default=5.4)
    ap.add_argument("--vx", type=float, default=0.4)
    ap.add_argument("--vy", type=float, default=0.4)
    ap.add_argument("--vz", type=float, default=0.4)

    ap.add_argument("--free_id", type=int, default=0)
    ap.add_argument("--unknown_id", type=int, default=255)
    ap.add_argument("--occupied_id_binary", type=int, default=1)

    args = ap.parse_args()

    grid = GridSpec(
        x_range=(args.x0, args.x1),
        y_range=(args.y0, args.y1),
        z_range=(args.z0, args.z1),
        voxel_size=(args.vx, args.vy, args.vz),
    )

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    lidarseg_idx = build_lidarseg_index(nusc)

    if args.use_semantic and len(lidarseg_idx) == 0:
        raise RuntimeError("use_semantic=True but lidarseg table not found. Ensure lidarseg is extracted under dataroot.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokens = [rec["token"] for rec in nusc.sample[: args.num_samples]]
    print(f"[GT] samples={len(tokens)} out_dir={out_dir}")
    print(f"[GT] grid_shape={grid.shape} use_semantic={args.use_semantic} closing_iters={args.densify_closing_iters}")

    for i, tok in enumerate(tokens):
        gt = generate_gt(
            nusc=nusc,
            lidarseg_idx=lidarseg_idx,
            sample_token=tok,
            grid=grid,
            free_id=args.free_id,
            unknown_id=args.unknown_id,
            occupied_id_binary=args.occupied_id_binary,
            use_semantic=args.use_semantic,
            semantic_dmax=args.semantic_dmax,
            semantic_k=args.semantic_k,
            semantic_vote_tau=args.semantic_vote_tau,
            densify_closing_iters=args.densify_closing_iters,
        )
        save_gt_npz(out_dir / f"{tok}.npz", gt)

        # quick stats print
        if (i + 1) % 5 == 0 or (i + 1) == len(tokens):
            sem = gt.semantics
            obs = gt.mask_lidar
            occ = (sem != args.free_id) & (sem != args.unknown_id) & obs
            free = (sem == args.free_id) & obs
            unk = (sem == args.unknown_id)
            print(f"  {i+1}/{len(tokens)} obs={obs.mean():.3f} occ={occ.mean():.4f} free={free.mean():.4f} unk={unk.mean():.3f}")

    print("Done.")


if __name__ == "__main__":
    main()
