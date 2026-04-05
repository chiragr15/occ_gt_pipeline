# GT Generation Backend
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud

from occ.main.types import GridSpec, Sample, OccupancyGT
from occ.gt.provider_base import GTProvider
from occ.gt.sweeps import load_multi_sweep_points
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion


@dataclass
class MergedGTConfig:
    free_id: int = 0
    unknown_id: int = 255
    occupied_id_binary: int = 1

    densify_closing_iters: int = 1

    use_semantic: bool = False
    semantic_dmax: float = 0.8
    semantic_k: int = 3
    semantic_vote_tau: float = 0.6
    num_sweeps: int = 1
    max_sweep_age_sec: float = 0.5


class MergedRaycastGTProvider(GTProvider):
    # Load Lidar points from single/multi-sweep
    # Voxelize lidar points(Aggregate and voxelize for multi-sweep)
    # Create initial OCCUPIED mask(sparse)
    # Densify using Closing
    # Ray-carve casting for FREE voxel labelling
    # If use_semantic - Label voxel center with semantic id from lidarseg

    def __init__(self, nusc: NuScenes, cfg: Optional[MergedGTConfig] = None):
        self.nusc = nusc
        self.cfg = cfg or MergedGTConfig()
        self._lidarseg_idx = self._build_lidarseg_index(nusc)

        if self.cfg.use_semantic and len(self._lidarseg_idx) == 0:
            raise RuntimeError(
                "use_semantic=True but NuScenes lidarseg table not available. "
                "Ensure lidarseg is extracted under dataroot and devkit can load it."
            )

    # lidarseg index
    def _build_lidarseg_index(self, nusc: NuScenes) -> Dict[str, str]:
        idx: Dict[str, str] = {}
        if not hasattr(nusc, "lidarseg"):
            return idx
        for rec in nusc.lidarseg:
            sd_token = rec.get("sample_data_token")
            fn = rec.get("filename")
            if sd_token and fn:
                idx[sd_token] = str(Path(nusc.dataroot) / fn)
        return idx


    # grid helpers(convert from world to voxel CF)
    def _world_to_voxel(self, xyz: np.ndarray, grid: GridSpec) -> np.ndarray:
        x0, _ = grid.x_range
        y0, _ = grid.y_range
        z0, _ = grid.z_range
        vx, vy, vz = grid.voxel_size
        ijk = np.empty_like(xyz, dtype=np.int32)
        ijk[:, 0] = np.floor((xyz[:, 0] - x0) / vx).astype(np.int32)
        ijk[:, 1] = np.floor((xyz[:, 1] - y0) / vy).astype(np.int32)
        ijk[:, 2] = np.floor((xyz[:, 2] - z0) / vz).astype(np.int32)
        return ijk

    # Check for voxel points in bound
    def _in_bounds(self, ijk: np.ndarray, shape: Tuple[int, int, int]) -> np.ndarray:
        X, Y, Z = shape
        return (
            (ijk[:, 0] >= 0) & (ijk[:, 0] < X) &
            (ijk[:, 1] >= 0) & (ijk[:, 1] < Y) &
            (ijk[:, 2] >= 0) & (ijk[:, 2] < Z)
        )

    # DDA traversal(approx voxel traversal algorithm)
    def _voxel_line_dda(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        a = a.astype(np.float32)
        b = b.astype(np.float32)
        d = b - a   # Get direction
        steps = int(np.max(np.abs(d)))
        if steps <= 0:
            return np.round(a).astype(np.int32)[None, :]    # Define number of steps between points
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)[:, None]
        pts = a[None, :] + t * d[None, :]   # Interpolate in continuous voxel space(float coordinates)
        vox = np.round(pts).astype(np.int32)    # Round to voxel integer and remove duplicates
        keep = np.ones((vox.shape[0],), dtype=bool)
        keep[1:] = np.any(vox[1:] != vox[:-1], axis=1)
        return vox[keep]

    # 6-neighbour Dilation and Erosion
    def _dilate_3d(self, mask: np.ndarray, iters: int = 1) -> np.ndarray:
        m = mask.copy()
        for _ in range(iters):
            p = np.pad(m, 1, mode="constant", constant_values=False)
            m = (
                p[1:-1,1:-1,1:-1] |
                p[2:,1:-1,1:-1] | p[:-2,1:-1,1:-1] |
                p[1:-1,2:,1:-1] | p[1:-1,:-2,1:-1] |
                p[1:-1,1:-1,2:] | p[1:-1,1:-1,:-2]
            )
        return m

    def _erode_3d(self, mask: np.ndarray, iters: int = 1) -> np.ndarray:
        m = mask.copy()
        for _ in range(iters):
            p = np.pad(m, 1, mode="constant", constant_values=False)
            m = (
                p[1:-1,1:-1,1:-1] &
                p[2:,1:-1,1:-1] & p[:-2,1:-1,1:-1] &
                p[1:-1,2:,1:-1] & p[1:-1,:-2,1:-1] &
                p[1:-1,1:-1,2:] & p[1:-1,1:-1,:-2]
            )
        return m

    def _closing_3d(self, mask: np.ndarray, iters: int = 1) -> np.ndarray:
        return self._erode_3d(self._dilate_3d(mask, iters=iters), iters=iters)

    # Semantic labelling using KNN and gating
    # Assign semantic label to voxel center if distance to neighbor < d_max and majority vote
    def _semantic_assign_nn_with_gate(
        self,
        dense_xyz: np.ndarray,
        labeled_xyz: np.ndarray,
        labeled_cls: np.ndarray,
        d_max: float,
        k: int,
        vote_tau: float,
        unknown_id: int,
    ) -> np.ndarray:
        if labeled_xyz.shape[0] == 0:
            return np.full((dense_xyz.shape[0],), unknown_id, dtype=np.int32)

        out = np.full((dense_xyz.shape[0],), unknown_id, dtype=np.int32)
        block = 2000
        for s in range(0, dense_xyz.shape[0], block):
            e = min(s + block, dense_xyz.shape[0])
            P = dense_xyz[s:e]
            d2 = np.sum((P[:, None, :] - labeled_xyz[None, :, :]) ** 2, axis=2)

            if k <= 1:
                j = np.argmin(d2, axis=1)
                d = np.sqrt(d2[np.arange(e - s), j])
                ok = d <= d_max
                out[s:e][ok] = labeled_cls[j[ok]].astype(np.int32)
            else:
                j = np.argpartition(d2, kth=k-1, axis=1)[:, :k]
                dmin = np.sqrt(np.min(d2[np.arange(e - s)[:, None], j], axis=1))
                ok = dmin <= d_max
                cls_k = labeled_cls[j].astype(np.int32)
                for bi in range(e - s):
                    if not ok[bi]:
                        continue
                    vals = cls_k[bi]
                    counts = np.bincount(vals, minlength=256)
                    c = int(np.argmax(counts))
                    if counts[c] / float(k) >= vote_tau:
                        out[s + bi] = c
        return out


    # plugable API
    def generate(self, sample: Sample, grid: GridSpec) -> OccupancyGT:
        cfg = self.cfg
        X, Y, Z = grid.shape

        semantics = np.full((X, Y, Z), cfg.unknown_id, dtype=np.int32)
        mask_lidar = np.zeros((X, Y, Z), dtype=np.bool_)

        # Load point cloud (single or multi-sweep)
        if cfg.num_sweeps <= 1:
            pc = LidarPointCloud.from_file(sample.lidar_path).points[:3].T.astype(np.float32)  # (N,3)
        else:
            pc = load_multi_sweep_points(
                nusc=self.nusc,
                sample_token=sample.sample_token,
                num_sweeps=int(cfg.num_sweeps),
                max_age_sec=float(cfg.max_sweep_age_sec),
            )

        # lidarseg (optional)
        labels = None
        if cfg.use_semantic:
            # Find sd_token via sample token (safer than trying to reverse from path)
            srec = self.nusc.get("sample", sample.sample_token)
            sd_token = srec["data"]["LIDAR_TOP"]
            seg_path = self._lidarseg_idx.get(sd_token)
            if seg_path is None:
                raise RuntimeError(f"No lidarseg for sample_data_token={sd_token}")
            labels = np.fromfile(seg_path, dtype=np.uint8)
            if labels.shape[0] != pc.shape[0]:
                raise RuntimeError(f"lidarseg length {labels.shape[0]} != points {pc.shape[0]}")

        # origin voxel
        origin_ijk = self._world_to_voxel(np.array([[0.0, 0.0, 0.0]], dtype=np.float32), grid)[0]
        if not (0 <= origin_ijk[0] < X and 0 <= origin_ijk[1] < Y and 0 <= origin_ijk[2] < Z):
            raise RuntimeError("Origin (0,0,0) outside grid. Expand grid ranges.")

        # voxelize hits
        ijk = self._world_to_voxel(pc, grid)
        m = self._in_bounds(ijk, grid.shape)
        ijk = ijk[m]
        pc_in = pc[m]
        labels_in = labels[m] if labels is not None else None

        # occupied mask (sparse hits)
        occ_mask = np.zeros((X, Y, Z), dtype=np.bool_)
        occ_mask[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True

        # densification
        if cfg.densify_closing_iters > 0:
            occ_mask = self._closing_3d(occ_mask, iters=cfg.densify_closing_iters)

        # ray carve free space
        for hit in ijk:
            line = self._voxel_line_dda(origin_ijk, hit)
            if line.shape[0] > 1:
                free_vox = line[:-1]
                fx, fy, fz = free_vox[:, 0], free_vox[:, 1], free_vox[:, 2]
                unk = semantics[fx, fy, fz] == cfg.unknown_id
                semantics[fx[unk], fy[unk], fz[unk]] = cfg.free_id
                mask_lidar[fx, fy, fz] = True
            mask_lidar[int(hit[0]), int(hit[1]), int(hit[2])] = True

        # mark occupied
        semantics[occ_mask] = cfg.occupied_id_binary
        mask_lidar[occ_mask] = True

        # semantic assignment onto occupied voxel centers
        if cfg.use_semantic:
            occ_idx = np.argwhere(occ_mask)
            if occ_idx.shape[0] > 0 and pc_in.shape[0] > 0 and labels_in is not None:
                x0, _ = grid.x_range
                y0, _ = grid.y_range
                z0, _ = grid.z_range
                vx, vy, vz = grid.voxel_size
                dense_xyz = np.stack([
                    x0 + (occ_idx[:, 0] + 0.5) * vx,
                    y0 + (occ_idx[:, 1] + 0.5) * vy,
                    z0 + (occ_idx[:, 2] + 0.5) * vz,
                ], axis=1).astype(np.float32)

                cls_dense = self._semantic_assign_nn_with_gate(
                    dense_xyz=dense_xyz,
                    labeled_xyz=pc_in.astype(np.float32),
                    labeled_cls=labels_in.astype(np.int32),
                    d_max=cfg.semantic_dmax,
                    k=cfg.semantic_k,
                    vote_tau=cfg.semantic_vote_tau,
                    unknown_id=cfg.unknown_id,
                )
                ok = cls_dense != cfg.unknown_id
                occ_ok = occ_idx[ok]
                semantics[occ_ok[:, 0], occ_ok[:, 1], occ_ok[:, 2]] = cls_dense[ok].astype(np.int32)

        meta = {
            "backend": "merged_occ3d_surroundocc_v1",
            "sample_token": sample.sample_token,
            "timestamp": sample.timestamp,
            "frame": "ego_lidar",
            "grid": {
                "x_range": grid.x_range,
                "y_range": grid.y_range,
                "z_range": grid.z_range,
                "voxel_size": grid.voxel_size,
                "shape": grid.shape,
            },
            "ids": {
                "free": cfg.free_id,
                "unknown": cfg.unknown_id,
                "occupied_binary": cfg.occupied_id_binary,
            },
            "use_semantic": bool(cfg.use_semantic),
            "semantic_gate": {"d_max": cfg.semantic_dmax, "k": cfg.semantic_k, "vote_tau": cfg.semantic_vote_tau},
            "densify_closing_iters": cfg.densify_closing_iters,
            "num_sweeps": int(cfg.num_sweeps),
            "max_sweep_age_sec": float(cfg.max_sweep_age_sec),
            "num_points": int(pc.shape[0]),
        }

        return OccupancyGT(semantics=semantics, mask_lidar=mask_lidar, mask_camera=None, meta=meta)