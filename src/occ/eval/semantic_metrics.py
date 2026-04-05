# Compute mIoU for semantic occupancy predictions
from __future__ import annotations
import numpy as np

def masked_semantic_miou(
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    num_classes: int,
    ignore_index: int | None = None,
) -> tuple[float, np.ndarray]:
    # pred, gt: int arrays [X,Y,Z]
    # mask: bool array [X,Y,Z] indicating eval region
    # num_classes: number of semantic classes (excluding ignore_index)
    # ignore_index: optional label to ignore in gt (e.g., 255)

    pred = pred.astype(np.int64)
    gt = gt.astype(np.int64)
    mask = mask.astype(bool)

    if ignore_index is not None:
        mask = mask & (gt != int(ignore_index))

    gt_m = gt[mask]
    pr_m = pred[mask]
    if gt_m.size == 0:
        return float("nan"), np.full((num_classes,), np.nan, dtype=np.float32)

    # Clamp to valid range
    valid = (gt_m >= 0) & (gt_m < num_classes) & (pr_m >= 0) & (pr_m < num_classes)
    gt_m = gt_m[valid]
    pr_m = pr_m[valid]
    if gt_m.size == 0:
        return float("nan"), np.full((num_classes,), np.nan, dtype=np.float32)

    cm = np.bincount(gt_m * num_classes + pr_m, minlength=num_classes * num_classes)
    cm = cm.reshape(num_classes, num_classes)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = tp + fp + fn
    iou = np.divide(tp, denom, out=np.full_like(tp, np.nan), where=(denom > 0))

    miou = float(np.nanmean(iou))
    return miou, iou.astype(np.float32)