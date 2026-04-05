from __future__ import annotations
import numpy as np
from ..main.types import GridSpec, Sample, OccupancyGT
from .provider_base import GTProvider

class DummyGTProvider(GTProvider):
    def __init__(self, unknown_id: int = 255, free_id: int = 0):
        self.unknown_id = unknown_id
        self.free_id = free_id

    def generate(self, sample: Sample, grid: GridSpec) -> OccupancyGT:
        X, Y, Z = grid.shape
        semantics = np.full((X, Y, Z), self.unknown_id, dtype=np.int32)
        mask_lidar = np.zeros((X, Y, Z), dtype=np.bool_)
        meta = {
            "backend": "dummy",
            "sample_token": sample.sample_token,
            "timestamp": sample.timestamp,
            "grid": {
                "x_range": grid.x_range, "y_range": grid.y_range, "z_range": grid.z_range,
                "voxel_size": grid.voxel_size, "shape": grid.shape,
            },
            "ids": {"free": self.free_id, "unknown": self.unknown_id},
            "frame": "ego_lidar",
        }
        return OccupancyGT(semantics=semantics, mask_lidar=mask_lidar, mask_camera=None, meta=meta)