# create a resusable loss function for models( For now simple BCE and IoU)
from __future__ import annotations
import torch
import torch.nn.functional as F

# BCE for binary grid
def masked_bce_with_logits(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    loss = loss * mask.float()
    denom = mask.float().sum().clamp_min(1.0)
    return loss.sum() / denom

@torch.no_grad()
def masked_iou_binary(
    logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    thresh: float = 0.5,
    eps: float = 1e-6,
) -> torch.Tensor:
    # Binary IoU on masked voxels
    # squeeze channel if present
    if logits.dim() == 5 and logits.size(1) == 1:
        logits = logits[:, 0]
    if target.dim() == 5 and target.size(1) == 1:
        target = target[:, 0]
    if mask.dim() == 5 and mask.size(1) == 1:
        mask = mask[:, 0]

    pred = (torch.sigmoid(logits) > thresh)
    tgt = (target > 0.5)
    m = mask.bool()

    pred = pred & m
    tgt = tgt & m

    inter = (pred & tgt).sum().float()
    union = (pred | tgt).sum().float()

    return inter / (union + eps)