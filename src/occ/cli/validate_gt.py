# Wrapper to validate GT and call on stats check from eval/gt_validation.py
# Call on single file or average over directory of files
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from occ.main.io import load_gt_npz
from occ.eval.gt_validation import stats as compute_stats_and_checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True, help="Directory with .npz GT files")
    ap.add_argument("--max_files", type=int, default=20)
    args = ap.parse_args()

    gt_dir = Path(args.gt_dir)
    files = sorted(gt_dir.glob("*.npz"))[: args.max_files]
    if not files:
        raise SystemExit(f"No .npz found in {gt_dir}")

    per_file = []
    for f in files:
        gt = load_gt_npz(f)
        per_file.append(compute_stats_and_checks(gt))

    # avergae over numeric keys from stats
    keys = per_file[0].keys()
    mean = {}
    for k in keys:
        vals = [d[k] for d in per_file]
        if isinstance(vals[0], (int, float, np.floating, np.integer)):
            mean[k] = float(np.mean(vals))

    print(f"Validated {len(files)} files from {gt_dir}")
    for k in sorted(mean.keys()):
        print(f"{k:>26}: {mean[k]:.6f}" if isinstance(mean[k], float) else f"{k:>26}: {mean[k]}")


if __name__ == "__main__":
    main()