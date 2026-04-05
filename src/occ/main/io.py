# The main input output file, to read/write GT data and also sanity check on formats
from __future__ import annotations
from pathlib import Path
import numpy as np
from .types import OccupancyGT

# Write GT to .npz file with same format as OccupancyGT
def save_gt_npz(path: str | Path, gt: OccupancyGT) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "semantics": gt.semantics.astype(np.int32),
        "mask_lidar": gt.mask_lidar.astype(np.bool_),
        "meta_json": np.array([_meta_to_json(gt.meta)], dtype=object),
    }
    if gt.mask_camera is not None:
        payload["mask_camera"] = gt.mask_camera.astype(np.bool_)

    np.savez_compressed(path, **payload)

# Load in GT in same format as an Object
def load_gt_npz(path: str | Path) -> OccupancyGT:
    data = np.load(path, allow_pickle=True)
    semantics = data["semantics"]
    mask_lidar = data["mask_lidar"]
    mask_camera = data["mask_camera"] if "mask_camera" in data.files else None
    meta = _json_to_meta(str(data["meta_json"][0]))
    return OccupancyGT(semantics=semantics, mask_lidar=mask_lidar, mask_camera=mask_camera, meta=meta)

# Helper to ensure read/write consistency
def _meta_to_json(meta: dict) -> str:
    import json
    return json.dumps(meta, sort_keys=True)

def _json_to_meta(s: str) -> dict:
    import json
    return json.loads(s)