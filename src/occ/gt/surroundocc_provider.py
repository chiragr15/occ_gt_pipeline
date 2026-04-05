# GT Interface for SurrounOcc's generation pipeline
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import subprocess
import numpy as np

from occ.main.types import GridSpec, Sample, OccupancyGT
from occ.gt.provider_base import GTProvider

@dataclass
class SurroundOccPaths:
    repo_root: Path  # path to third_party/SurroundOcc
    # Placeholder for SurroundOcc specific GT generation
    generator_script: Path | None = None

class SurroundOccGTProvider(GTProvider):
    """
    Wrap SurroundOcc's GT generation pipeline behind the GTProvider interface
    Output is Occ3D-style OccupancyGT (.npz)
    """
    def __init__(self, repo_root: str = "third_party/SurroundOcc"):
        self.paths = SurroundOccPaths(repo_root=Path(repo_root).resolve())

        if not self.paths.repo_root.exists():
            raise FileNotFoundError(f"SurroundOcc repo not found at {self.paths.repo_root}")

        self.paths.generator_script = None

    def generate(self, sample: Sample, grid: GridSpec) -> OccupancyGT:
        raise NotImplementedError(
            
        )
        