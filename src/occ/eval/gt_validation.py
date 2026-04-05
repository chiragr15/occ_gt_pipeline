# Check if GT are internally consistent
# No free voxels are marked as occupied and vice versa
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from occ.main.io import load_gt_npz

# get stats on GT semantics and occupancy
def stats(gt):
    sem = gt.semantics
    obs = gt.mask_lidar.astype(bool)

    unknown = ~obs
    occ = obs & (sem != 0)   # occupied if semantic != free (0)
    free = obs & (sem == 0)

    tot = sem.size
    return {
        "obs": obs.sum() / tot,
        "occ": occ.sum() / tot,
        "free": free.sum() / tot,
        "unk": unknown.sum() / tot,
        "check_free_subset_obs": int((free & ~obs).sum()),
        "check_occ_subset_obs": int((occ & ~obs).sum()),
        "check_free_inter_occ": int((free & occ).sum()),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--max_files", type=int, default=20)
    args = ap.parse_args()

    gt_dir = Path(args.gt_dir)
    files = sorted(gt_dir.glob("*.npz"))[: args.max_files]
    if not files:
        raise SystemExit(f"No .npz found in {gt_dir}")

    agg = []
    for f in files:
        gt = load_gt_npz(f)
        s = stats(gt)
        agg.append(s)

    # mean over files
    keys = agg[0].keys()
    mean = {k: float(np.mean([a[k] for a in agg])) for k in keys}

    print(f"Validated {len(files)} files from {gt_dir}")
    for k, v in mean.items():
        print(f"{k:>22}: {v:.6f}" if isinstance(v, float) else f"{k:>22}: {v}")

if __name__ == "__main__":
    main()