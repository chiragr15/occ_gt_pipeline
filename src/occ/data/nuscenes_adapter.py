# Data loader/wrapper specific to Nuscenes
from __future__ import annotations
from pathlib import Path
from nuscenes.nuscenes import NuScenes
from ..main.types import Sample

class NuScenesAdapter:
    def __init__(self, dataroot: str, version: str = "v1.0-mini", verbose: bool = False):
        self.dataroot = str(Path(dataroot))
        self.nusc = NuScenes(version=version, dataroot=self.dataroot, verbose=verbose)

    def first_n_samples(self, n: int) -> list[str]:
        return [rec["token"] for rec in self.nusc.sample[:n]]

    # Sample using a token, and output 'Sample' object data
    def get_sample(self, sample_token: str) -> Sample:
        sample = self.nusc.get("sample", sample_token)
        sd_token = sample["data"]["LIDAR_TOP"]
        sd = self.nusc.get("sample_data", sd_token)
        lidar_path = self.nusc.get_sample_data_path(sd_token)
        return Sample(sample_token=sample_token, timestamp=sd["timestamp"], lidar_path=lidar_path)