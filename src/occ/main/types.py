# Define a set of structured data types to keep GT and data independant of any model/dataset format
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

@dataclass(frozen=True)
class GridSpec:
    x_range: Tuple[float, float]
    y_range: Tuple[float, float]
    z_range: Tuple[float, float]
    voxel_size: Tuple[float, float, float]  # SurroundOcc uses [200,200,16] by default

    @property   # Convert physical bounds into voxel grid shape
    def shape(self) -> Tuple[int, int, int]:
        nx = int(np.round((self.x_range[1] - self.x_range[0]) / self.voxel_size[0]))
        ny = int(np.round((self.y_range[1] - self.y_range[0]) / self.voxel_size[1]))
        nz = int(np.round((self.z_range[1] - self.z_range[0]) / self.voxel_size[2]))
        return (nx, ny, nz)

@dataclass  # Extract data from <dataset>(specific to NuScenes in this case)
class Sample:
    sample_token: str
    timestamp: int
    lidar_path: str

@dataclass  # Standardized GT format, according to Occ3D challenge
class OccupancyGT:
    semantics: np.ndarray          # (X,Y,Z) int32
    mask_lidar: np.ndarray         # (X,Y,Z) bool
    mask_camera: Optional[np.ndarray]   # bool voxel if observed by camera
    meta: Dict