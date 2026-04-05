# Demo script to test pipeline(load GT, run simple model, compute loss)
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch

from occ.main.io import load_gt_npz
from occ.models.losses import masked_bce_with_logits, masked_iou_binary
from occ.eval.semantic_metrics import masked_semantic_miou
from occ.models.placeholders import make_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", required=True)
    ap.add_argument("--model", default="fbocc", choices=["fbbev", "fbocc", "protoocc"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--steps", type=int, default=5, help="Just to show repeated forward+loss")
    args = ap.parse_args()

    gt_dir = Path(args.gt_dir)
    files = sorted(gt_dir.glob("*.npz"))
    if not files:
        raise SystemExit(f"No .npz files found in {gt_dir}")

    device = torch.device(args.device)
    model = make_model(args.model).to(device)
    model.eval()  # only get inference, loss(no training)


    for i in range(min(args.steps, len(files))):
        f = files[i]
        gt = load_gt_npz(f)

        sem = torch.from_numpy(gt.semantics.astype(np.int32)).to(device)
        mask = torch.from_numpy(gt.mask_lidar.astype(np.bool_)).to(device)

        # binary occupancy target- occupied if semantic != 0
        target = ((sem != 0) & mask).float()

        X, Y, Z = sem.shape
        x = torch.zeros((1, 1, X, Y, Z), device=device)  # dummy input
        logits = model(x)  # (1,1,X,Y,Z)


        # loss + IoU (masked)
        loss = masked_bce_with_logits(logits, target[None, None], mask[None, None])
        iou = masked_iou_binary(logits, target[None, None], mask[None, None])

        obs_ratio = mask.float().mean().item()
        occ_ratio = target.float().mean().item()

        # Semantic mIoU (occupied-only, semantic-labeled voxels)
        sem_np = gt.semantics.astype(np.int32)
        mask_np = gt.mask_lidar.astype(bool)

        free_id = 0
        unknown_id = 255
        occupied_binary_id = 1

        # Semantic-labeled occupied voxels = observed & occupied & has semantic class (not {free, unknown, binary_occ})
        mask_sem = mask_np & (sem_np != free_id) & (sem_np != unknown_id) & (sem_np != occupied_binary_id)

        obs_vox = int(mask_np.sum())
        occ_vox = int((mask_np & (sem_np != free_id)).sum())
        sem_vox = int(mask_sem.sum())

        sem_cov_obs = sem_vox / max(obs_vox, 1)
        sem_cov_occ = sem_vox / max(occ_vox, 1)

        # fraction of ALL voxels (grid-wide), usually tiny
        sem_labeled_ratio = float(mask_sem.mean())

        sem_miou_str = "N/A"
        if sem_vox > 0:
            gt_labels = sem_np[mask_sem]
            num_classes = 32
            majority = int(np.bincount(gt_labels, minlength=num_classes).argmax())
            pred_sem = np.full_like(sem_np, majority, dtype=np.int32)

            sem_miou, _ = masked_semantic_miou(
                pred=pred_sem,
                gt=sem_np,
                mask=mask_sem,
                num_classes=num_classes,
                ignore_index=None,
            )
            sem_miou_str = f"{sem_miou:.4f}"

        # Optional: make binary IoU interpretable for an untrained placeholder
        pred_occ_ratio = (((logits[0, 0] > 0) & mask).float().mean().item())

        print(
            f"[{i}] {f.name} | loss={loss.item():.6f} | iou={iou.item():.4f} | pred_occ={pred_occ_ratio:.4f} | "
            f"obs={obs_ratio:.4f} | occ={occ_ratio:.4f} | "
            f"sem_labeled={sem_labeled_ratio:.4f} | sem_cov_obs={sem_cov_obs:.4f} | sem_cov_occ={sem_cov_occ:.4f} | "
            f"sem_mIoU={sem_miou_str}"
        )

if __name__ == "__main__":
    main()