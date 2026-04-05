# Main file to create GT from CLI(read data, call GT generation, write data)
from __future__ import annotations
import argparse
from pathlib import Path

from nuscenes.nuscenes import NuScenes
from occ.gt.merged_provider import MergedRaycastGTProvider, MergedGTConfig
from occ.main.types import GridSpec
from occ.main.io import save_gt_npz
from occ.data.nuscenes_adapter import NuScenesAdapter
from occ.gt.dummy_provider import DummyGTProvider

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--version", default="v1.0-mini")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_samples", type=int, default=10)
    ap.add_argument("--backend", default="dummy", choices=["dummy","merged", "surroundocc","occ3d"])
    ap.add_argument("--use_semantic", action="store_true")
    ap.add_argument("--semantic_dmax", type=float, default=0.8)
    ap.add_argument("--semantic_k", type=int, default=3)
    ap.add_argument("--semantic_vote_tau", type=float, default=0.6)
    ap.add_argument("--densify_closing_iters", type=int, default=1)
    ap.add_argument("--num_sweeps", type=int, default=1)
    ap.add_argument("--max_sweep_age_sec", type=float, default=0.5)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = GridSpec(
        x_range=(-40.0, 40.0),
        y_range=(-40.0, 40.0),
        z_range=(-1.0, 5.4),
        voxel_size=(0.4, 0.4, 0.4),
    )

    adapter = NuScenesAdapter(dataroot=args.dataroot, version=args.version, verbose=False)
    tokens = adapter.first_n_samples(args.num_samples)

    if args.backend == "dummy":
        provider = DummyGTProvider(unknown_id=255, free_id=0)
    else:
        nusc_devkit = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
        # Call MergedGTGeneration Provider API
        cfg = MergedGTConfig(
            use_semantic=bool(args.use_semantic),
            semantic_dmax=float(args.semantic_dmax),
            semantic_k=int(args.semantic_k),
            semantic_vote_tau=float(args.semantic_vote_tau),
            densify_closing_iters=int(args.densify_closing_iters),
            num_sweeps = int(args.num_sweeps),  # for multi-sweep( avoid large values to reduce ghosting)
            max_sweep_age_sec=float(args.max_sweep_age_sec),
        )

        if args.use_semantic and args.num_sweeps > 1:
            raise SystemExit("Semantic GT with --num_sweeps > 1 is not supported yet (lidarseg labels are per-sweep). Use --num_sweeps 1 or implement per-sweep label aggregation.")

        provider = MergedRaycastGTProvider(nusc=nusc_devkit, cfg=cfg)

    for t in tokens:
        sample = adapter.get_sample(t) 
        gt = provider.generate(sample, grid)    # GT generation API call
        suffix = f"s{args.num_sweeps}"
        if args.use_semantic:
            suffix += "_sem"

        save_gt_npz(out_dir / f"{t}_{suffix}.npz", gt)  # save per sample GT in OccupancyGT format as .npz file

    print(f"Wrote {len(tokens)} GT files to {out_dir}")

if __name__ == "__main__":
    main()