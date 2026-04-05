# Base interface between different GT dataset providers(SurroundOcc, Occ3D,etc)
from __future__ import annotations
from abc import ABC, abstractmethod
from ..main.types import GridSpec, Sample, OccupancyGT

# Placeholder to ensure all data converted to common format
class GTProvider(ABC):
    @abstractmethod
    def generate(self, sample: Sample, grid: GridSpec) -> OccupancyGT:
        raise NotImplementedError